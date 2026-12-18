import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import rich
import typer
from typing import Annotated
import re
import json
from pydantic import BaseModel, Field, TypeAdapter
from google import genai
from google.genai import types
import os
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())
KEY = os.getenv("GOOGLEAPI")
MODEL = "gemini-3.8-flash"
client = genai.Client(api_key=KEY)


PROMPT = """
Твоя роль: Senior дата-аналітик.
Тобі приходить запит на виконання завдання за допомогою Pandas. Датасет зберігається у файлі csv.
Вивід: код Python/pandas, який задовільняє запит.
Опирайся виключно на дані з наданого JSON. Не вигадуй чисел або даних, яких немає у датасеті. Не змінюй, не додавай та не видаляй дані з датасету. 
Не імпортуй pandas, matplotlib, numpy. Ці бібліотеки вже імпортовані як:
pandas = pd, matplotlib.pyplot = plt, numpy = np.
Не застосовуй print().
"""


class To_Pandas_report(BaseModel):
    code: str


def collect_stats(df: pd.DataFrame) -> dict:
    print('Collecting statistics...')

    collected_stats = dict()

    collected_stats["row_number"] = df.shape[0]
    collected_stats["column_number"] = len(df.columns)
    collected_stats["column_names"] = df.columns.tolist()
    collected_stats["column_types"] = df.dtypes.astype(str).to_dict()
    collected_stats["na_values_number_overall"] = df.isna().sum().sum()
    collected_stats["duplicated_number"] = df.duplicated().sum()

    collected_stats['columns'] = {}
    for col in df.columns:
        collected_stats["columns"][col] = {}

    col_num = df.select_dtypes(include="number")
    col_str = df.select_dtypes(include=["object", "category", "string"])

    for col in df.columns:
        col_vals = df.loc[:,col]
        collected_stats['columns'][col]["na_values_number"] = col_vals.isna().sum()
        collected_stats['columns'][col]["na_percentage"] = (col_vals.isna().mean()*100).round(2)
        if col in col_num:
            collected_stats['columns'][col]["min"] = col_vals.min()
            collected_stats['columns'][col]["max"] = col_vals.max()
            collected_stats['columns'][col]["mean"] = col_vals.mean()
            collected_stats['columns'][col]["median"] = col_vals.median()
            collected_stats['columns'][col]["std"] = col_vals.std()
            q1_col = col_vals.quantile(0.25)
            q3_col = col_vals.quantile(0.75)
            iqr_col = q3_col-q1_col
            resid_threshold = [q1_col-1.5*iqr_col, q3_col+1.5*iqr_col]
            resid_count = ((col_vals < resid_threshold[0]) | (col_vals > resid_threshold[-1])).sum()
            collected_stats['columns'][col]["Q1"] = q1_col
            collected_stats['columns'][col]["Q3"] = q3_col
            collected_stats['columns'][col]["IQR"] = iqr_col
            collected_stats['columns'][col]["residuals"] = resid_count
        elif col in col_str:
            collected_stats['columns'][col]["unique_values"] = col_vals.nunique()
            collected_stats['columns'][col]["top5_by_freq"] = col_vals.value_counts().head(5).to_dict()

    return collected_stats


def llm_analyze(stats: dict, filename: str, request: str):
    print('Analyzing content...')

    json_dump = json.dumps(
        stats,
        ensure_ascii=False,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)
    )

    llm_output = client.models.generate_content(
        model=MODEL,
        contents=f"{PROMPT}\n\nСтатистика датасету (JSON):\n{json_dump}\n\nШлях до датасету: '{filename}'\n\nЗапит: '{request}'",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=To_Pandas_report
        )
    )

    output = To_Pandas_report.model_validate_json(llm_output.text)
    return output


def think(filename: str, request: str):
    df = pd.read_csv(filename)
    if df.empty:
        return "Dataset is empty. Nothing to analyze."
    stats = collect_stats(df)
    #for key, value in stats.items():
    #    print(f'{key}: {value}')
    output = llm_analyze(stats, filename, request)
    return output


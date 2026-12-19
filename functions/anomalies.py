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
from functions import data_stats
import os
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())
KEY = os.getenv("GOOGLEAPI")
MODEL = "gemini-3.8-flash"
client = genai.Client(api_key=KEY)

PROMPT = """
Твоя роль: Senior дата-аналітик.
Тобі надаються статистика датасету, метрика з періодом із потенційною аномалією. Ти маєш проаналізувати дані у розрізах (наприклад, по каналах, країнах, платформах), знайти сегменти з найбільшим внеском у зміну, і сформулювати гіпотезу причини.
Вивід: пояснення аномалії.
Опирайся виключно на цифри з наданого JSON. Не вигадуй чисел, яких немає у статистиці. Не вигадуй інформації, якої не видно у датасеті. 
"""


class Anomalies_report(BaseModel):
    anomaly_or_not: str
    explanation: str
    possible_reason: str
    recommendations: str


def llm_analyze(stats: dict, metric: str, start_period: str, end_period: str):
    print('Analyzing content...')

    json_dump = json.dumps(
        stats,
        ensure_ascii=False,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)
    )

    llm_output = client.models.generate_content(
        model=MODEL,
        contents=f"{PROMPT}\n\nСтатистика датасету (JSON):\n{json_dump}\n\nГоловна метрика: {metric}\n\nПеріод: від {start_period} до {end_period}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Anomalies_report
        )
    )

    output = Anomalies_report.model_validate_json(llm_output.text)
    return output


def anomalies(filename: str, metric: str, start_period: str, end_period: str):
    df = pd.read_csv(filename)
    if df.empty:
        return "Dataset is empty. Nothing to analyze."
    if metric not in df.columns:
        return f"{metric} doesn't exist in dataset"
    if not pd.api.types.is_numeric_dtype(df[metric]):
        return f"{metric} is not numeric"

    stats = data_stats.collect_stats(df, [metric, start_period, end_period])
    if type(stats) is not dict:
        return stats
    output = llm_analyze(stats, metric, start_period, end_period)
    return output


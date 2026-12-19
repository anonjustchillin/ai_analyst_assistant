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
Тобі приходить запит на виконання завдання за допомогою Pandas. Датасет називається df.
Вивід: код Python/pandas, який задовільняє запит. Результат виконання коду запиши у змінну result.
Опирайся виключно на дані з наданого JSON. Не вигадуй чисел або даних, яких немає у датасеті. Не змінюй, не додавай та не видаляй дані з датасету. 
Не імпортуй pandas, matplotlib, numpy. Ці бібліотеки вже імпортовані як:
pandas = pd, matplotlib.pyplot = plt, numpy = np.
Не застосовуй print().
"""


class To_Pandas_report(BaseModel):
    code: str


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
    stats = data_stats.collect_stats(df)
    #for key, value in stats.items():
    #    print(f'{key}: {value}')
    output = llm_analyze(stats, filename, request)
    return output


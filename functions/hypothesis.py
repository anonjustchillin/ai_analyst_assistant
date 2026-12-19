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
Вивід: 5 гіпотез.
Приклади гіпотез: "Користувачі з каналу X мають retention у 2 рази нижчий — варто розібратися чому»", "Є аномальний пік активності у вівторок — можливо, технічна проблема".
Опирайся виключно на цифри з наданого JSON. Не вигадуй чисел, яких немає у статистиці. Не вигадуй інформації, якої не видно у датасеті. 
"""


class Hypothesis_report(BaseModel):
    hypotheses: Annotated[list[str], Field(min_length=5, max_length=5)]


def llm_analyze(stats: dict):
    print('Analyzing content...')

    json_dump = json.dumps(
        stats,
        ensure_ascii=False,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)
    )

    llm_output = client.models.generate_content(
        model=MODEL,
        contents=f"{PROMPT}\n\nСтатистика датасету (JSON):\n{json_dump}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Hypothesis_report
        )
    )

    output = Hypothesis_report.model_validate_json(llm_output.text)
    return output


def hypothesis(filename: str):
    df = pd.read_csv(filename)
    if df.empty:
        return "Dataset is empty. Nothing to analyze."
    stats = data_stats.collect_stats(df)
    #for key, value in stats.items():
    #    print(f'{key}: {value}')
    output = llm_analyze(stats)
    return output


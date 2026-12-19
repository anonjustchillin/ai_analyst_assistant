import pandas as pd
import json
from pydantic import BaseModel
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
Вивід: структурований звіт.
Склад звіту: типи колонок, пропуски, аномалії, розподіли ключових змінних, перші висновки про якість даних.
Опирайся виключно на цифри з наданого JSON. Не вигадуй чисел, яких немає у статистиці. 
"""


class EDA_report(BaseModel):
    data_quality_summary: str
    missing_values_analysis: str
    anomalies_analysis: str
    data_characteristics: str
    insights: str
    recommendations: str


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
            response_schema=EDA_report
        )
    )

    output = EDA_report.model_validate_json(llm_output.text)
    return output


def eda(filename: str):
    df = pd.read_csv(filename)
    if df.empty:
        return "Dataset is empty. Nothing to analyze."
    stats = data_stats.collect_stats(df)
    #for key, value in stats.items():
    #    print(f'{key}: {value}')
    output = llm_analyze(stats)
    return output


import pandas as pd
from pydantic import BaseModel
from functions import data_stats, access_llm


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


def eda(filename: str):
    df = pd.read_csv(filename)
    if df.empty:
        return "Dataset is empty. Nothing to analyze."
    stats = data_stats.collect_stats(df)
    #for key, value in stats.items():
    #    print(f'{key}: {value}')
    output = access_llm.llm_analyze(stats, PROMPT, EDA_report)
    return output


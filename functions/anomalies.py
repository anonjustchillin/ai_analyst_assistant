import pandas as pd
from pydantic import BaseModel
from functions import data_stats, access_llm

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


def anomalies(filename: str, metric: str, start_period: str, end_period: str):
    df = pd.read_csv(filename)
    if df.empty:
        return "Dataset is empty. Nothing to analyze."
    if metric not in df.columns:
        return f"{metric} doesn't exist in dataset"
    if not pd.api.types.is_numeric_dtype(df[metric]):
        return f"{metric} is not numeric"

    stats = data_stats.collect_stats(df, anomaly_data=[metric, start_period, end_period])
    if type(stats) is not dict:
        return stats
    output = access_llm.llm_analyze(stats, PROMPT+f"Головна метрика: {metric}\n\nПеріод: від {start_period} до {end_period}", Anomalies_report)
    return output


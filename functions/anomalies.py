import pandas as pd
from pydantic import BaseModel
from functions import data_stats, access_llm
from prompts import prompt_list


class Anomalies_report(BaseModel):
    anomaly_or_not: str
    explanation: str
    possible_reason: str
    recommendations: str


def anomalies(filename: str, metric: str, start_period: str, end_period: str, prompt_level=2):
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
    prompt = prompt_list.get_prompt('a', prompt_level)
    output = access_llm.llm_analyze(stats, prompt+f"Головна метрика: {metric}\n\nПеріод: від {start_period} до {end_period}", Anomalies_report)
    return output


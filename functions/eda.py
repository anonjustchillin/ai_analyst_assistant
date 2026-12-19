import pandas as pd
from pydantic import BaseModel
from functions import data_stats, access_llm
from prompts import prompt_list


class EDA_report(BaseModel):
    data_quality_summary: str
    missing_values_analysis: str
    anomalies_analysis: str
    data_characteristics: str
    insights: str
    recommendations: str


def eda(filename: str, prompt_level=2):
    df = pd.read_csv(filename)
    if df.empty:
        return "Dataset is empty. Nothing to analyze."
    stats = data_stats.collect_stats(df)
    prompt = prompt_list.get_prompt('eda', prompt_level)
    output = access_llm.llm_analyze(stats, prompt, EDA_report)
    return output


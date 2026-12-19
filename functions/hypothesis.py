import pandas as pd
from typing import Annotated
from pydantic import BaseModel, Field
from functions import data_stats, access_llm


PROMPT = """
Твоя роль: Senior дата-аналітик.
Вивід: 5 гіпотез.
Приклади гіпотез: "Користувачі з каналу X мають retention у 2 рази нижчий — варто розібратися чому»", "Є аномальний пік активності у вівторок — можливо, технічна проблема".
Опирайся виключно на цифри з наданого JSON. Не вигадуй чисел, яких немає у статистиці. Не вигадуй інформації, якої не видно у датасеті. 
"""


class Hypothesis_report(BaseModel):
    hypotheses: Annotated[list[str], Field(min_length=5, max_length=5)]


def hypothesis(filename: str):
    df = pd.read_csv(filename)
    if df.empty:
        return "Dataset is empty. Nothing to analyze."
    stats = data_stats.collect_stats(df, type_process='h')
    output = access_llm.llm_analyze(stats, PROMPT, Hypothesis_report)
    return output


import pandas as pd
from typing import Annotated
from pydantic import BaseModel, Field
from functions import data_stats, access_llm
from prompts import prompt_list


class Hypothesis_report(BaseModel):
    hypotheses: Annotated[list[str], Field(min_length=5, max_length=5)]


def hypothesis(filename: str, prompt_level=2):
    df = pd.read_csv(filename)
    if df.empty:
        return "Dataset is empty. Nothing to analyze."
    stats = data_stats.collect_stats(df, type_process='h')
    prompt = prompt_list.get_prompt('h', prompt_level)
    output = access_llm.llm_analyze(stats, prompt, Hypothesis_report)
    return output


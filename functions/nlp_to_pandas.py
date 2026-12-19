import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pydantic import BaseModel
from functions import data_stats, access_llm
from prompts import prompt_list


class To_Pandas_report(BaseModel):
    code: str


def execute_code(output, filename: str):
    df = pd.read_csv(filename)
    try:
        local_vars = {}
        exec(output.code, {"pd": pd, "np": np, "plt": plt, "df": df}, local_vars)
        result = local_vars.get("result")
        print(result)
    except Exception as e:
        print(f"Code execution error: {e}")


def think(filename: str, request: str, prompt_level=1):
    df = pd.read_csv(filename)
    if df.empty:
        return "Dataset is empty. Nothing to analyze."
    stats = data_stats.collect_stats(df, type_process='nlp')
    prompt = prompt_list.get_prompt('nlp', prompt_level)
    output = access_llm.llm_analyze(stats, prompt+" Запит: "+request, To_Pandas_report)
    return output


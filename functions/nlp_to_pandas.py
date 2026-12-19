import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pydantic import BaseModel
from functions import data_stats, access_llm


PROMPT = """
Твоя роль: Senior дата-аналітик.
Тобі приходить запит на виконання завдання за допомогою Pandas. Датасет називається df.
Вивід: код Python/pandas, який задовільняє запит. Результат виконання коду запиши у змінну result.
Опирайся виключно на дані з наданого JSON. Не вигадуй чисел або даних, яких немає у датасеті. Не змінюй, не додавай та не видаляй дані з датасету. 
Не імпортуй pandas, matplotlib, numpy. Ці бібліотеки вже імпортовані як:
pandas = pd, matplotlib.pyplot = plt, numpy = np.
Не застосовуй print().
Якщо твоє завдання - зробити візуалізацію, то додай титулку, мітки по вісям x, y, та в кінці plt.show().
"""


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


def think(filename: str, request: str):
    df = pd.read_csv(filename)
    if df.empty:
        return "Dataset is empty. Nothing to analyze."
    stats = data_stats.collect_stats(df, type_process='nlp')
    output = access_llm.llm_analyze(stats, PROMPT+" Запит: "+request, To_Pandas_report)
    return output


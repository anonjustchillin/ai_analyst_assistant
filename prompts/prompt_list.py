from prompts.eda import *
from prompts.hypothesis import *
from prompts.nlp_to_pandas import *
from prompts.anomalies import *

ROLE = """
Твоя роль: Senior дата-аналітик.
"""

WARNING_ANOMALY_MSSG = """У датасеті є аномалії!!!"""
WARNING_IMPOSSIBLE_MSSG = """Виконання запиту є неможливим!!!"""

WARNING_ANOMALY = f"Якщо ти помітиш критичні аномалії (наприклад, повна відсутність даних, зависокі або занизькі числа, пропущені значення, однакові групи з різним написанням, аномальні дати), то додай обов'язково у виводі цю фразу: \"{WARNING_ANOMALY_MSSG}\"."

WARNING_IMPOSSIBLE = f"Якщо для виконання запиту відсутні потрібних колонок або запит є незрозумілим, то замість коду напиши цю фразу: \"{WARNING_IMPOSSIBLE_MSSG}\", та додай пояснення, чому виконання є неможливим."


def get_prompt(task='eda', level=1):
    prompt = """"""
    prompt += ROLE
    prompt += """\n"""
    if task == 'h':
        prompt += PROMPT_HYPOTHESIS[level]
        prompt += """\n"""
        prompt += WARNING_ANOMALY
    elif task == 'a':
        prompt += PROMPT_ANOMALIES[level]
        prompt += """\n"""
        prompt += WARNING_ANOMALY
    elif task == 'nlp':
        prompt += PROMPT_NLP[level]
        prompt += """\n"""
        prompt += WARNING_IMPOSSIBLE
    else:
        prompt += PROMPT_EDA[level]
        prompt += """\n"""
        prompt += WARNING_ANOMALY
    return prompt
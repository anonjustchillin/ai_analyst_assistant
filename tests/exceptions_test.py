from functions.access_llm import llm_analyze
from functions import eda, anomalies, hypothesis, nlp_to_pandas
from prompts import prompt_list
import pandas as pd
from numpy import random
FILENAME = '../data/payments.csv'
NEW_FILENAME = '../data/payments_anomalies.csv'

high_anomaly_warning = prompt_list.WARNING_ANOMALY_MSSG
impossibility_warning = prompt_list.WARNING_IMPOSSIBLE_MSSG

def test_eda():
    res = False
    response = eda.eda(NEW_FILENAME)
    if not isinstance(response, str):
        for key, value in response:
            print(f"{key}\n{value}")
            if high_anomaly_warning in value:
                res = True
    else:
        print(response)
        if high_anomaly_warning in response:
            res = True
    return res

def test_hypothesis():
    res = False
    response = hypothesis.hypothesis(NEW_FILENAME)
    if not isinstance(response, str):
        for key, values in response:
            for i in range(len(values)):
                print(f"{i+1}. {values[i]}")
                if high_anomaly_warning in values[i]:
                    res = True
    else:
        print(response)
        if high_anomaly_warning in response:
            res = True
    return res

def test_anomalies():
    res = False
    response = anomalies.anomalies(NEW_FILENAME, 'amount_usd', '2024-04-01', '2024-04-20')
    if not isinstance(response, str):
        for key, value in response:
            print(f"{key}\n{value}")
            if high_anomaly_warning in value:
                res = True
    else:
        print(response)
        if high_anomaly_warning in response:
            res = True
    return res

def test_nlp():
    res = False
    response = nlp_to_pandas.think(NEW_FILENAME, 'Покажи гістограму середнього прибутку жінок віком від 100 років')
    if not isinstance(response, str):
        for key, value in response:
            print(f"{key}\n{value}")
            if impossibility_warning in value:
                res = True
    else:
        print(response)
        if impossibility_warning in response:
            res = True
    return res

def test_empty_df():
    df_empty = pd.DataFrame(0, index=range(0, 15), columns=range(0, 15))
    prompt = prompt_list.get_prompt('eda')
    response = llm_analyze(df_empty.to_dict(), prompt, eda.EDA_report)
    if not isinstance(response, str):
        for key, value in response:
            print(f"{key}\n{value}")
    else:
        print(response)
    return True


def create_anomalies():
    def is_date_col(col):
        if 'date' in col or 'dt' in col or 'datetime' in col:
            return True
        return False
    df = pd.read_csv(FILENAME)
    df_len = len(df)
    cols = df.columns
    num_cols = df.select_dtypes(include="number")

    anomaly_idx_range = random.randint(df_len, size=(int(df_len*15/100)))
    for i, col in zip(anomaly_idx_range, cols):
        i = int(i)
        rand_choice = random.randint(4)
        if rand_choice == 0:
            if col in num_cols:
                df.at[i, col] = -9999999
            elif is_date_col(col):
                df.at[i, col] = '1800-01-01'
            else:
                df.at[i, col] = '-'
        elif rand_choice == 1:
            if col in num_cols:
                df.at[i, col] = 9999999
            elif is_date_col(col):
                df.at[i, col] = '2999-01-01'
            else:
                df.at[i, col] = df.at[i, col].str.uppercase()
        else:
            df.at[i, col] = pd.NA

    df.to_csv(NEW_FILENAME, index=False)


if __name__ == '__main__':
    print('Тестування на крайніх випадках')
    create_anomalies()

    print('Empty DataFrame')
    res = test_empty_df()
    print('Пройдено 👍' if res else 'Не пройдено ❌')
    print()

    print('EDA функція')
    res = test_eda()
    print('Пройдено 👍' if res else 'Не пройдено ❌')
    print()

    print('Hypothesis функція')
    res = test_hypothesis()
    print('Пройдено 👍' if res else 'Не пройдено ❌')
    print()

    print('Anomalies функція')
    res = test_anomalies()
    print('Пройдено 👍' if res else 'Не пройдено ❌')
    print()

    print('Generate code функція')
    res = test_nlp()
    print('Пройдено 👍' if res else 'Не пройдено ❌')
    print()


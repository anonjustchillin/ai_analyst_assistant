from functions import eda, anomalies, hypothesis, nlp_to_pandas

FILENAME = '../data/payments.csv'

def test_eda(level: int):
    response = eda.eda(FILENAME, level)
    if not isinstance(response, str):
        for key, value in response:
            print(f"{key}\n{value}")
    else:
        print(response)

def test_hypothesis(level: int):
    response = hypothesis.hypothesis(FILENAME, level)
    if not isinstance(response, str):
        for key, value in response:
            print(f"{key}\n{value}")
    else:
        print(response)

def test_anomalies(level: int):
    response = anomalies.anomalies(FILENAME, 'amount_usd', '2024-04-01', '2024-04-20', level)
    if not isinstance(response, str):
        for key, value in response:
            print(f"{key}\n{value}")
    else:
        print(response)

def test_nlp(level: int):
    response = nlp_to_pandas.think(FILENAME, "Покажи суми оплат за id фіч та їхні графіки гістограм.", level)
    if not isinstance(response, str):
        for key, value in response:
            print(f"{key}\n{value}")
    else:
        print(response)



if __name__ == '__main__':
    print('Ітерація промптів')
    for i in range(3):
        print('Рівень '.upper(), i)
        test_eda(i)
        print()
        test_hypothesis(i)
        print()
        test_anomalies(i)
        print()
        test_nlp(i)
        print()
        print()

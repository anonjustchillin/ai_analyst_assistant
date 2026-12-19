import rich
import typer
from typing import Annotated
import os
from functions import eda, anomalies, hypothesis, nlp_to_pandas

SAVED_FILENAME = "saved.txt"

app = typer.Typer()


def get_filename():
    if os.path.isfile(SAVED_FILENAME):
        with open(SAVED_FILENAME, "r") as file:
            filename = file.read().strip()
        return filename
    else:
        return ""


def save_curr_filename(filename: str):
    with open(SAVED_FILENAME, "w") as file:
        file.write(filename)
        file.write("\n")


def check_user_response(text: str) -> bool:
    text += '[y/n] '
    response = input(text)
    if response.lower() == 'y':
        return True
    else:
        return False


@app.command()
def generate_code(request: str):
    print("Generating code")
    if request == "":
        print('Specify your request.')
    else:
        filename = get_filename()
        if filename == "":
            print('Filename not found.')
        else:
            response = nlp_to_pandas.think(filename, request)
            print(response)
            if not isinstance(response, str):
                choice = check_user_response("Execute generated code?")
                if choice:
                    response = nlp_to_pandas.execute_code(response, filename)
                    print(response)
                    print()


@app.command()
def find_anomalies(metric: str, start_period: str, end_period: str):
    print("Finding anomalies")
    filename = get_filename()
    if filename == "":
        print('Filename not found.')
    else:
        response = anomalies.anomalies(filename, metric, start_period, end_period)
        print(response)


@app.command()
def make_hypothesis():
    print("Making hypothesis")
    filename = get_filename()
    if filename == "":
        print('Filename not found.')
    else:
        response = hypothesis.hypothesis(filename)
        print(response)


@app.command()
def view_eda():
    print("EDA")
    filename = get_filename()
    if filename == "":
        print('Filename not found.')
    else:
        response = eda.eda(filename)
        print(response)


@app.command()
def upload_csv(filename: Annotated[str, typer.Argument()]):
    if os.path.isfile(filename):
        if not filename.lower().endswith(".csv"):
            print('File must be csv.')
        else:
            FILENAME = get_filename()
            if FILENAME == "":
                save_curr_filename(filename)
                print('Filename saved.')
            elif FILENAME != filename:
                choice = check_user_response(f'Remove previously saved file ({FILENAME})?')
                if choice:
                    save_curr_filename(filename)
                    print('Filename saved.')
                else:
                    print('Filename not saved. Current filename: ', FILENAME)
    else:
        print('File not found.')
    print()


if __name__ == "__main__":
    app()


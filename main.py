from rich import print
import typer
from typing import Annotated
import os
from functions import eda, anomalies, hypothesis, nlp_to_pandas
from prompts import prompt_list

SAVED_FILENAME = "saved.txt"
LINES = '---------------------------------'

app = typer.Typer()

high_anomaly_warning = prompt_list.WARNING_ANOMALY_MSSG
impossibility_warning = prompt_list.WARNING_IMPOSSIBLE_MSSG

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


def output_response(response, error=False):
    if not isinstance(response, str):
        for key, value in response:
            print(f"[blue]{key.capitalize()}[/blue]")
            if isinstance(value, list):
                for i in range(len(value)):
                    print(f"[green]{i+1}[/green].{value[i]}")
                print()
            else:
                print(f"{value}")
    elif error:
        print(f"[red bold]{response}[/red bold]")
    else:
        if high_anomaly_warning in response or impossibility_warning in response:
            print(f"[red bold]Увага!!![/red bold]")
        print(f"[bold]{response}[/bold]")
    print(LINES)


@app.command()
def generate_code(request: str, prompt_level=2):
    print("Generating code")
    if request == "":
        output_response('Specify your request.')
    elif prompt_level > 2 or not isinstance(prompt_level, int):
        output_response(f"Prompt level {prompt_level} doesn't exist. Use from 0 to 2")
    else:
        filename = get_filename()
        if filename == "":
            output_response(f'File {filename} not found.', True)
        else:
            response = nlp_to_pandas.think(filename, request, prompt_level)
            output_response(response)
            if not isinstance(response, str):
                choice = check_user_response("Execute generated code?")
                if choice:
                    nlp_to_pandas.execute_code(response, filename)


@app.command()
def find_anomalies(metric: str, start_period: str, end_period: str, prompt_level=2):
    print("Finding anomalies")
    filename = get_filename()
    if filename == "":
        output_response(f'File {filename} not found.', True)
    elif prompt_level > 2 or not isinstance(prompt_level, int):
        output_response(f"Prompt level {prompt_level} doesn't exist. Use from 0 to 2")
    else:
        response = anomalies.anomalies(filename, metric, start_period, end_period, prompt_level)
        output_response(response)


@app.command()
def make_hypothesis(prompt_level=2):
    print("Making hypothesis")
    filename = get_filename()
    if filename == "":
        output_response(f'File {filename} not found.', True)
    elif prompt_level > 2 or not isinstance(prompt_level, int):
        output_response(f"Prompt level {prompt_level} doesn't exist. Use from 0 to 2")
    else:
        response = hypothesis.hypothesis(filename, prompt_level)
        output_response(response)


@app.command()
def view_eda(prompt_level=2):
    print("EDA")
    filename = get_filename()
    if filename == "":
        output_response(f'File {filename} not found.', True)
    elif prompt_level > 2 or not isinstance(prompt_level, int):
        output_response(f"Prompt level {prompt_level} doesn't exist. Use from 0 to 2")
    else:
        response = eda.eda(filename, prompt_level)
        output_response(response)


@app.command()
def upload_csv(filename: Annotated[str, typer.Argument()]):
    if os.path.isfile(filename):
        if not filename.lower().endswith(".csv"):
            output_response('File must be csv.', True)
        else:
            FILENAME = get_filename()
            if FILENAME == "":
                save_curr_filename(filename)
                output_response('Filename saved.')
            elif FILENAME != filename:
                choice = check_user_response(f'Remove previously saved file ({FILENAME})?')
                if choice:
                    save_curr_filename(filename)
                    output_response('Filename saved.')
                else:
                    output_response('Filename not saved. Current filename: '+FILENAME)
    else:
        output_response(f'File {filename} not found.', True)
    print()


if __name__ == "__main__":
    app()


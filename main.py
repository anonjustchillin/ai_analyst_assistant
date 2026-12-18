import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import rich
import typer
from typing import Annotated
from pydantic import BaseModel
from google import genai
import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())
key = os.getenv("GOOGLEAPI")

SAVED_FILENAME = "saved.txt"

#client = genai.Client(api_key=key)
#
#interaction = client.interactions.create(
#    model="gemini-3.8-flash",
#    input="How is the weather in London?",
#)
#print(interaction.output_text)

app = typer.Typer()


def save_curr_filename(filename: str):
    with open(SAVED_FILENAME, "w") as file:
        file.write(filename)
        file.write("\n")
        file.close()


def check_user_response(text: str) -> bool:
    text += '[y/n] '
    response = input(text)
    if response.lower() == 'y':
        return True
    else:
        return False


@app.command()
def generate_code():
    print("generate code")


@app.command()
def find_anomalies():
    print("find anomalies")


@app.command()
def make_hypothesis():
    print("hypothesis")


@app.command()
def eda():
    print("EDA")


@app.command()
def upload_csv(filename: Annotated[str, typer.Argument()]):
    if os.path.isfile(filename):
        if os.path.isfile(SAVED_FILENAME):
            with open(SAVED_FILENAME, "w") as file:
                FILENAME = file.read()
                file.close()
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
            save_curr_filename(filename)
            print('Filename saved.')
    else:
        print('File not found.')
    print()


if __name__ == "__main__":
    app()


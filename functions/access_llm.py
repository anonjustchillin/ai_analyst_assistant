import json
from google import genai
from google.genai import types
import os
from dotenv import load_dotenv, find_dotenv
from google.genai.errors import ServerError
from pydantic import BaseModel
import time

load_dotenv(find_dotenv())

KEY = os.getenv("GOOGLEAPI")
MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.6-flash"]
client = genai.Client(api_key=KEY, http_options=types.HttpOptions(timeout=30000))


def llm_analyze(stats: dict, prompt: str, Report: type[BaseModel]):
    print('Analyzing content...')

    json_dump = json.dumps(
        stats,
        ensure_ascii=False,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)
    )

    i=0
    while True:
        try:
            llm_output = client.models.generate_content(
                model=MODELS[i],
                contents=f"{prompt}\n\nСтатистика датасету (JSON):\n{json_dump}",
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=Report
                )
            )
            output = Report.model_validate_json(llm_output.text)
            break
        except ServerError as e:
            print(f"Server Error on {MODELS[i]}: {e}")
            time.sleep(3)
            i += 1
            if i == len(MODELS):
                output = "Failed to connect to Google API."
                break
            else:
                print('Changing model...')

    return output

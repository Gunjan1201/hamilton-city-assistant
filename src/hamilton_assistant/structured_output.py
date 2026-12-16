
import os

from dotenv import load_dotenv
from openai import OpenAI

from hamilton_assistant.schemas import CityQuestion

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY was not found.")

client = OpenAI(api_key=api_key)

response = client.responses.parse(
    model="gpt-6-luna",
    input=[
        {
            "role": "system",
            "content": (
                "You classify questions about municipal services. "
                "Choose the most appropriate category from the schema. "
                "Do not answer the user's question. "
                "If the question is unrelated to the listed categories, "
                "use 'other'."
            ),
        },
        {
            "role": "user",
            "content": "When is my garbage collected?",
        },
    ],
    text_format=CityQuestion,
    max_output_tokens=150,
)

result = response.output_parsed

if result is None:
    raise RuntimeError("The model did not return a parsed response.")

print("\nStructured response:")
print(result)

print("\nJSON output:")
print(result.model_dump_json(indent=2))

print(f"\nTokens used: {response.usage.total_tokens}")

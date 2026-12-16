
import os

from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env
load_dotenv()

# Read the API key
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY was not found in the .env file.")

# Create the API client
client = OpenAI(api_key=api_key)

# Send a request to the model
response = client.responses.create(
    model="gpt-6-luna",
    input="Explain what a municipal building permit is in two simple sentences.",
    max_output_tokens=100,
)

# Display the response
print("\nAssistant:")
print(response.output_text)

# Display token usage
print("\nToken usage:")
print(f"Input tokens: {response.usage.input_tokens}")
print(f"Output tokens: {response.usage.output_tokens}")
print(f"Total tokens: {response.usage.total_tokens}")


import os

import openai
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY was not found.")

# Set a 30-second timeout.
# The SDK handles eligible retries automatically.
client = OpenAI(
    api_key=api_key,
    timeout=30.0,
)

messages = []

print("Hamilton City Assistant - Conversation Test")
print("Type 'exit' to end the conversation.\n")

while True:
    user_message = input("You: ")

    if user_message.lower() == "exit":
        print("Conversation ended.")
        break

    messages.append({
        "role": "user",
        "content": user_message,
    })

    try:
        response = client.responses.create(
            model="gpt-6-luna",
            input=messages,
            max_output_tokens=250,
        )

        assistant_message = response.output_text

        print(f"\nAssistant: {assistant_message}\n")

        messages.append({
            "role": "assistant",
            "content": assistant_message,
        })

        print(
            f"Tokens used in this request: "
            f"{response.usage.total_tokens}\n"
        )

    except openai.APITimeoutError:
        messages.pop()
        print("The API request timed out. Please try again.\n")

    except openai.APIConnectionError:
        messages.pop()
        print("Could not connect to the API. Check your internet connection.\n")

    except openai.AuthenticationError:
        messages.pop()
        print("Authentication failed. Check your API key.\n")

    except openai.RateLimitError as error:
        messages.pop()
        print(f"Rate or usage limit reached: {error}\n")

    except openai.APIStatusError as error:
        messages.pop()
        print(
            f"API returned an error. "
            f"Status code: {error.status_code}\n"
        )

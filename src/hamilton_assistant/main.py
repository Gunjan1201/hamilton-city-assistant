
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY was not found.")

client = OpenAI(api_key=api_key)

# Store conversation history
messages = []

print("Hamilton City Assistant - Conversation Test")
print("Type 'exit' to end the conversation.\n")

while True:
    # Get the user's message
    user_message = input("You: ")

    if user_message.lower() == "exit":
        print("Conversation ended.")
        break

    # Add the user's message to history
    messages.append({
        "role": "user",
        "content": user_message,
    })

    # Send the complete conversation history
    response = client.responses.create(
        model="gpt-6-luna",
        input=messages,
        max_output_tokens=250,
    )

    assistant_message = response.output_text

    print(f"\nAssistant: {assistant_message}\n")

    # Add the assistant's response to history
    messages.append({
        "role": "assistant",
        "content": assistant_message,
    })

    print(
        f"Tokens used in this request: "
        f"{response.usage.total_tokens}\n"
    )

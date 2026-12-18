import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from hamilton_assistant.tools import (
    SEARCH_CITY_WEBSITE,
    run_tool,
)

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY was not found.")

client = OpenAI(
    api_key=api_key,
    timeout=30.0,
)

# Ask the model a question and provide the available tool.
response = client.responses.create(
    model="gpt-6-luna",
    instructions=(
        "You are the Hamilton City Assistant. "
        "Use the search_city_website tool for questions "
        "about City of Hamilton information. "
        "Only provide factual answers supported by information "
        "returned from the tool. "
        "If the tool returns a simulated result or no verified "
        "information, clearly tell the user that you cannot "
        "verify the answer. Never invent city information."
    ),
    input="What are the opening hours of Hamilton City Hall?",
    tools=[SEARCH_CITY_WEBSITE],
    tool_choice="required",
    max_output_tokens=150,
)

# Inspect the model's response for a tool call.
for item in response.output:
    if item.type != "function_call":
        continue

    print(f"Tool requested: {item.name}")
    print(f"Arguments: {item.arguments}")

    # Convert the JSON arguments into a Python dictionary.
    arguments = json.loads(item.arguments)

    # Our application executes the Python function.
    result = run_tool(item.name, arguments)

    print(f"Tool result: {result}")

    if result.get("status") != "success":
        print(
            "\nAssistant: I couldn't verify this information "
            "from the official City of Hamilton website."
        )
    continue

    # Send the tool result back to the model.
    final_response = client.responses.create(
        model="gpt-6-luna",
        previous_response_id=response.id,
        input=[
            {
                "type": "function_call_output",
                "call_id": item.call_id,
                "output": json.dumps(result),
            }
        ],
        max_output_tokens=300,
    )

    print("\nFinal response status:")
    print(final_response.status)

    print("\nFinal response output:")
    for output_item in final_response.output:
        print(output_item)

    print("\nFinal assistant response:")
    print(repr(final_response.output_text))

    print("\nIncomplete details:")
    print(final_response.incomplete_details)

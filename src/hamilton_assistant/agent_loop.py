from hamilton_assistant.tools import run_tool


def answer(question, model, max_steps=5):
    messages = [
        {
            "role": "user",
            "content": question,
        }
    ]

    for step in range(max_steps):
        # Ask the model what to do next.
        reply = model(messages)

        # If the model has a final answer, return it.
        if reply["type"] == "text":
            return reply["text"]

        # Otherwise, execute the requested tool.
        if reply["type"] == "tool_call":
            result = run_tool(reply["name"], reply["args"])

            print(f"Tool call: {reply['name']}({reply['args']})")
            print(f"Tool result: {result}\n")

            # Record both the tool request and its result.
            messages.append(
                {
                    "role": "assistant",
                    "call": reply,
                }
            )

            messages.append(
                {
                    "role": "tool",
                    "content": result,
                }
            )

    # Stop if the model keeps requesting tools.
    return "Stopped: reached the maximum number of steps."


def stub_model(messages):
    """
    Simulates a model without making an API request.

    First, it requests a tool.
    After receiving the tool result, it responds to the user.
    """

    if any(message["role"] == "tool" for message in messages):
        return {
            "type": "text",
            "text": (
                "I couldn't verify this information from "
                "the official City of Hamilton website."
            ),
        }

    return {
        "type": "tool_call",
        "id": "call_1",
        "name": "search_city_website",
        "args": {
            "query": "Hamilton City Hall opening hours",
        },
    }


if __name__ == "__main__":
    result = answer(
        "What are Hamilton City Hall's opening hours?",
        stub_model,
    )

    print(f"Assistant: {result}")

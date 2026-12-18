from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from hamilton_assistant.providers import OpenAIProvider
from hamilton_assistant.trace_store import TraceStore


def main():
    load_dotenv()

    client = OpenAI(
        timeout=30.0,
        max_retries=0,
    )

    database_path = Path("data/api_smoke_test_traces.db")
    database_path.parent.mkdir(parents=True, exist_ok=True)

    trace_store = TraceStore(database_path)

    provider = OpenAIProvider(
        client=client,
        model="gpt-6-luna",
        max_output_tokens=100,
        max_attempts=1,
        trace_store=trace_store,
    )

    messages = [
        {
            "role": "user",
            "content": "Reply with exactly: API connection successful.",
        }
    ]

    print("Sending one test request to OpenAI...")

    response = provider.generate(messages)

    print("\nResponse:")
    print(response)

    records = trace_store.get_all()
    trace = records[-1]

    print("\nRequest details:")
    print(f"Model: {trace['model']}")
    print(f"Input tokens: {trace['input_tokens']}")
    print(f"Output tokens: {trace['output_tokens']}")
    print(f"Latency: {trace['latency_ms']:.2f} ms")
    print(f"Estimated cost: ${trace['estimated_cost']:.8f} USD")
    print(f"Status: {trace['status']}")
    print(f"Trace database: {database_path}")


if __name__ == "__main__":
    main()

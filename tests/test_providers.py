
from hamilton_assistant.providers import (
    OpenAIProvider,
    SimulatedLocalProvider,
)


def test_simulated_local_provider():
    provider = SimulatedLocalProvider()

    messages = [
        {
            "role": "user",
            "content": "When is garbage collected?",
        }
    ]

    result = provider.generate(messages)

    assert "Simulated local response" in result
    assert "When is garbage collected?" in result


def test_openai_provider_uses_injected_client():
    class FakeResponse:
        output_text = "Mocked response"

    class FakeResponses:
        def create(self, **kwargs):
            assert kwargs["model"] == "test-model"
            assert kwargs["max_output_tokens"] == 100
            assert kwargs["input"][0]["content"] == "Hello"

            return FakeResponse()

    class FakeClient:
        responses = FakeResponses()

    provider = OpenAIProvider(
        client=FakeClient(),
        model="test-model",
        max_output_tokens=100,
    )

    result = provider.generate([
        {
            "role": "user",
            "content": "Hello",
        }
    ])

    assert result == "Mocked response"

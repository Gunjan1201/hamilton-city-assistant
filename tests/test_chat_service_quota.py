import pytest

from hamilton_assistant.api.service import ChatService
from hamilton_assistant.context_pipeline import ContextPipeline
from hamilton_assistant.db.quota_repository import QuotaExceededError
from hamilton_assistant.providers import ModelUsage


class FakeQuotaRepository:
    def __init__(self):
        self.reservations = []
        self.settlements = []
        self.releases = []

    def reserve_tokens(self, **kwargs):
        self.reservations.append(kwargs)
        return {
            "request_id": "11111111-1111-4111-8111-111111111111",
            "status": "reserved",
        }

    def settle_tokens(self, **kwargs):
        self.settlements.append(kwargs)
        return {"status": "settled"}

    def release_tokens(self, **kwargs):
        self.releases.append(kwargs)
        return {"status": "released"}


class FakeProvider:
    def __init__(self, fail=False):
        self.fail = fail
        self.called = False

    def generate(
        self,
        messages,
        *,
        context_trace_id=None,
        usage_callback=None,
    ):
        self.called = True

        if self.fail:
            raise RuntimeError("Provider failed.")

        if usage_callback:
            usage_callback(
                ModelUsage(
                    model="test-model",
                    input_tokens=20,
                    output_tokens=10,
                    estimated_cost_usd=None,
                )
            )

        return "Test answer."

    def stream(
        self,
        messages,
        *,
        context_trace_id=None,
        usage_callback=None,
    ):
        self.called = True

        yield "Test "
        yield "answer."

        if usage_callback:
            usage_callback(
                ModelUsage(
                    model="test-model",
                    input_tokens=20,
                    output_tokens=10,
                    estimated_cost_usd=None,
                )
            )


def create_service(provider, quota_repository):
    return ChatService(
        provider=provider,
        context_pipeline=ContextPipeline(environment="development"),
        quota_repository=quota_repository,
        daily_token_limit=1000,
    )


def test_chat_service_reserves_and_settles_quota():
    provider = FakeProvider()
    quota = FakeQuotaRepository()
    service = create_service(provider, quota)

    result = service.reply("How do I recycle?")

    assert result["answer"] == "Test answer."
    assert provider.called is True

    assert len(quota.reservations) == 1
    assert quota.reservations[0]["estimated_tokens"] > 0

    assert len(quota.settlements) == 1
    assert quota.settlements[0]["input_tokens"] == 20
    assert quota.settlements[0]["output_tokens"] == 10
    assert quota.settlements[0]["status"] == "success"

    assert quota.releases == []


def test_chat_service_releases_reservation_after_provider_failure():
    provider = FakeProvider(fail=True)
    quota = FakeQuotaRepository()
    service = create_service(provider, quota)

    with pytest.raises(RuntimeError, match="Provider failed"):
        service.reply("How do I recycle?")

    assert len(quota.reservations) == 1
    assert quota.settlements == []
    assert len(quota.releases) == 1


def test_chat_service_quota_rejection_prevents_provider_call():
    provider = FakeProvider()
    quota = FakeQuotaRepository()

    def reject_reservation(**kwargs):
        raise QuotaExceededError("Daily token quota exceeded.")

    quota.reserve_tokens = reject_reservation

    service = create_service(provider, quota)

    with pytest.raises(QuotaExceededError):
        service.reply("How do I recycle?")

    assert provider.called is False
    assert quota.settlements == []
    assert quota.releases == []


def test_chat_service_stream_settles_usage_after_completion():
    provider = FakeProvider()
    quota = FakeQuotaRepository()
    service = create_service(provider, quota)

    _, stream = service.stream_reply("How do I recycle?")

    assert "".join(stream) == "Test answer."

    assert len(quota.reservations) == 1
    assert len(quota.settlements) == 1
    assert quota.settlements[0]["input_tokens"] == 20
    assert quota.releases == []


def test_chat_service_releases_reservation_after_interrupted_stream():
    class InterruptedProvider(FakeProvider):
        def stream(
            self,
            messages,
            *,
            context_trace_id=None,
            usage_callback=None,
        ):
            self.called = True
            yield "Partial answer."
            raise RuntimeError("Stream interrupted.")

    provider = InterruptedProvider()
    quota = FakeQuotaRepository()
    service = create_service(provider, quota)

    _, stream = service.stream_reply("How do I recycle?")

    with pytest.raises(RuntimeError, match="Stream interrupted"):
        list(stream)

    assert len(quota.reservations) == 1
    assert quota.settlements == []
    assert len(quota.releases) == 1


def test_chat_service_releases_reservation_when_stream_is_closed_before_iteration():
    provider = FakeProvider()
    quota = FakeQuotaRepository()
    service = create_service(provider, quota)

    _, stream = service.stream_reply("How do I recycle?")

    assert len(quota.reservations) == 1

    stream.close()

    assert quota.settlements == []
    assert len(quota.releases) == 1


def test_chat_service_releases_reservation_when_stream_creation_fails():
    class FailingStreamProvider(FakeProvider):
        def stream(
            self,
            messages,
            *,
            context_trace_id=None,
            usage_callback=None,
        ):
            self.called = True
            raise RuntimeError("Stream creation failed.")

    provider = FailingStreamProvider()
    quota = FakeQuotaRepository()
    service = create_service(provider, quota)

    with pytest.raises(RuntimeError, match="Stream creation failed"):
        service.stream_reply("How do I recycle?")

    assert len(quota.reservations) == 1
    assert quota.settlements == []
    assert len(quota.releases) == 1


def test_duplicate_usage_callback_keeps_first_report():
    quota = FakeQuotaRepository()
    service = create_service(FakeProvider(), quota)

    callback, state = service._create_usage_callback(
        request_id="11111111-1111-4111-8111-111111111111",
        conversation_id="test-conversation",
    )

    callback(
        ModelUsage(
            model="test-model",
            input_tokens=20,
            output_tokens=10,
            estimated_cost_usd=None,
        )
    )

    callback(
        ModelUsage(
            model="different-model",
            input_tokens=99,
            output_tokens=88,
            estimated_cost_usd=None,
        )
    )

    assert len(quota.settlements) == 1
    assert quota.settlements[0]["input_tokens"] == 20
    assert quota.settlements[0]["output_tokens"] == 10
    assert state["input_tokens"] == 20
    assert state["output_tokens"] == 10
    assert state["settled"] is True


def test_failed_quota_settlement_does_not_release_ambiguous_reservation():
    class FailingQuotaRepository(FakeQuotaRepository):
        def settle_tokens(self, **kwargs):
            self.settlements.append(kwargs)
            raise RuntimeError("Settlement failed.")

    quota = FailingQuotaRepository()
    service = create_service(FakeProvider(), quota)

    request_id = "11111111-1111-4111-8111-111111111111"

    callback, state = service._create_usage_callback(
        request_id=request_id,
        conversation_id="test-conversation",
    )

    with pytest.raises(RuntimeError, match="Settlement failed"):
        callback(
            ModelUsage(
                model="test-model",
                input_tokens=20,
                output_tokens=10,
                estimated_cost_usd=None,
            )
        )

    service._release_reservation(request_id, state)

    assert state["usage_received"] is True
    assert state["attempted"] is True
    assert state["settled"] is False
    assert state["input_tokens"] == 20
    assert state["output_tokens"] == 10
    assert quota.releases == []

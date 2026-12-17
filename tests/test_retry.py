from hamilton_assistant.retry import NonRetryableError
from hamilton_assistant.retry import RetryableError, call_with_retry


def test_retries_after_temporary_failure():
    attempts = 0
    delays = []

    def fake_operation():
        nonlocal attempts
        attempts += 1

        if attempts < 3:
            raise RetryableError("Temporary server error")

        return "Success"

    def fake_sleep(seconds):
        delays.append(seconds)

    result = call_with_retry(
        fake_operation,
        max_attempts=3,
        base_delay=1,
        sleep=fake_sleep,
        random_value=lambda: 0.5,
    )

    assert result == "Success"
    assert attempts == 3
    assert delays == [0.5, 1.0]


def test_stops_after_max_attempts():
    attempts = 0

    def fake_operation():
        nonlocal attempts
        attempts += 1
        raise RetryableError("Server unavailable")

    try:
        call_with_retry(
            fake_operation,
            max_attempts=3,
            sleep=lambda seconds: None,
            random_value=lambda: 0.5,
        )
    except RetryableError:
        pass
    else:
        raise AssertionError("Expected RetryableError")

    assert attempts == 3

def test_does_not_retry_permanent_errors():
    attempts = 0

    def fake_operation():
        nonlocal attempts
        attempts += 1
        raise NonRetryableError("Invalid API key")

    try:
        call_with_retry(
            fake_operation,
            max_attempts=3,
            sleep=lambda seconds: None,
        )
    except NonRetryableError:
        pass
    else:
        raise AssertionError("Expected NonRetryableError")

    assert attempts == 1

def test_respects_retry_after():
    attempts = 0
    delays = []

    def fake_operation():
        nonlocal attempts
        attempts += 1

        if attempts == 1:
            raise RetryableError(
                "Rate limited",
                retry_after=5,
            )

        return "Success"

    result = call_with_retry(
        fake_operation,
        max_attempts=3,
        max_delay=10,
        sleep=lambda seconds: delays.append(seconds),
    )

    assert result == "Success"
    assert attempts == 2
    assert delays == [5]

def test_retry_after_respects_max_delay():
    attempts = 0
    delays = []

    def fake_operation():
        nonlocal attempts
        attempts += 1

        if attempts == 1:
            raise RetryableError(
                "Rate limited",
                retry_after=30,
            )

        return "Success"

    result = call_with_retry(
        fake_operation,
        max_attempts=3,
        max_delay=10,
        sleep=lambda seconds: delays.append(seconds),
    )

    assert result == "Success"
    assert attempts == 2
    assert delays == [10]
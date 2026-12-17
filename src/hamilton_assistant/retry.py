
import random
import time


class RetryableError(Exception):
    """An error that may succeed if the operation is tried again."""

    def __init__(self, message, retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


class NonRetryableError(Exception):
    """An error that should not be retried."""


def call_with_retry(
    operation,
    max_attempts=3,
    base_delay=1.0,
    max_delay=10.0,
    sleep=time.sleep,
    random_value=random.random,
):
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    for attempt in range(max_attempts):
        try:
            return operation()

        except NonRetryableError:
            # Permanent errors should immediately stop execution.
            raise

        except RetryableError as error:
            # Do not wait after the final failed attempt.
            if attempt == max_attempts - 1:
                raise

            # Respect the provider's Retry-After instruction.
            if error.retry_after is not None:
                delay = min(
                    max(error.retry_after, 0),
                    max_delay,
                )

            # Otherwise, use exponential backoff with jitter.
            else:
                exponential_delay = min(
                    base_delay * (2 ** attempt),
                    max_delay,
                )

                delay = random_value() * exponential_delay

            print(
                f"Attempt {attempt + 1} failed. "
                f"Retrying in {delay:.2f} seconds..."
            )

            sleep(delay)

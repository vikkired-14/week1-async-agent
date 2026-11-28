import os

import pytest

os.environ.setdefault("GOOGLE_API_KEY", "test-google-api-key")
os.environ.setdefault("LANGSMITH_TRACING", "false")


@pytest.fixture(autouse=True)
def reset_flaky_state():
    """Keep tests isolated by clearing the in-memory TXN-503 retry counter."""
    from week1_async_agent.agent import _flaky_attempts

    _flaky_attempts.clear()
    yield
    _flaky_attempts.clear()

import pytest

_ISOLATED_ENV = (
    "OPENROUTER_API_KEY",
    "OPENROUTER_BASE_URL",
    "LANGSMITH_API_KEY",
    "HOPTRACE_MODELS_DIR",
    "HOPTRACE_QDRANT_URL",
    "HOPTRACE_LANGSMITH_PROJECT",
    "HOPTRACE_CONCURRENCY",
    "HOPTRACE_CAP_APPROVALS",
    "LANGSMITH_TRACING",
    "HOPTRACE_DATA_DIR",
    "HOPTRACE_RUNS_DIR",
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's real shell environment out of every test."""
    for name in _ISOLATED_ENV:
        monkeypatch.delenv(name, raising=False)

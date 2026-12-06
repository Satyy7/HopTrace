"""Central settings, loaded from environment variables and the repo-root `.env` file."""

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Process-wide configuration.

    Third-party keys keep their conventional names (``OPENROUTER_API_KEY``,
    ``LANGSMITH_API_KEY``) so their SDKs and our code read the same variable;
    project-specific settings use the ``HOPTRACE_`` prefix.
    """

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openrouter_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("OPENROUTER_API_KEY")
    )
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        validation_alias=AliasChoices("OPENROUTER_BASE_URL"),
    )
    langsmith_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("LANGSMITH_API_KEY")
    )
    langsmith_project: str = Field(
        default="hoptrace", validation_alias=AliasChoices("HOPTRACE_LANGSMITH_PROJECT")
    )
    models_dir: Path | None = Field(
        default=None, validation_alias=AliasChoices("HOPTRACE_MODELS_DIR")
    )
    qdrant_url: str = Field(
        default="http://127.0.0.1:6333", validation_alias=AliasChoices("HOPTRACE_QDRANT_URL")
    )
    concurrency: int = Field(
        default=8, ge=1, le=10, validation_alias=AliasChoices("HOPTRACE_CONCURRENCY")
    )
    # Comma-separated categories explicitly approved to run between 80% and 100% of their cap.
    cap_approvals: str = Field(default="", validation_alias=AliasChoices("HOPTRACE_CAP_APPROVALS"))
    # The test split is refused unless this is set (HOPTRACE_ALLOW_TEST_SPLIT=1).
    allow_test_split: bool = Field(
        default=False, validation_alias=AliasChoices("HOPTRACE_ALLOW_TEST_SPLIT")
    )
    data_dir: Path = Field(
        default=REPO_ROOT / "data", validation_alias=AliasChoices("HOPTRACE_DATA_DIR")
    )
    runs_dir: Path = Field(
        default=REPO_ROOT / "runs", validation_alias=AliasChoices("HOPTRACE_RUNS_DIR")
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached process-wide settings."""
    return Settings()

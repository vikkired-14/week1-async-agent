# pydantic-settings reads .env into the Settings object but does NOT export keys
# into os.environ. Calling load_dotenv() ensures LangSmith and provider SDKs
# continue picking up LANGSMITH_* and GOOGLE_API_KEY from the process environment.
from functools import lru_cache

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: SecretStr = Field(description="Google API key for Gemini model access")
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "week1-async-agent"

    primary_model: str = "google_genai:gemini-3.5-flash-lite"
    fallback_model: str = "google_genai:gemini-3.5-flash-lite"

    agent_timeout_seconds: float = Field(default=25000.0, gt=0)
    stream_timeout_seconds: float = Field(default=30000.0, gt=0)
    agent_recursion_limit: int = Field(default=8, ge=2, le=25)
    tool_max_retries: int = Field(default=2, ge=0, le=5)

    # Database & RAG embeddings
    database_url: str = "postgresql://triage:triage_dev@localhost:5432/triage_db"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = Field(default=768, ge=128, le=2000)


@lru_cache
def get_settings() -> Settings:
    return Settings()

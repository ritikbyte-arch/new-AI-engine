"""Typed configuration. Secrets come from the environment or an env file, never from code."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="HISAI_", env_file=ROOT / ".env", extra="ignore")

    enabled: bool = True
    disabled_capabilities: list[str] = Field(default_factory=list)

    # HIS connector
    his_base_url: str = "http://127.0.0.1:5257/api/internal/ai/v1/"
    his_client_cert: str | None = None
    his_client_key: str | None = None
    his_ca_file: str | None = None
    his_timeout_seconds: float = 10.0

    # delegated token: only the HIS public key lives here, so this server cannot mint tokens
    delegation_public_key_file: Path = ROOT / ".secrets" / "delegation_public.pem"
    delegation_issuer: str = "HISWEBAPI"
    delegation_audience: str = "his-ai"

    redis_url: str | None = None
    database_url: str = f"sqlite+aiosqlite:///{(ROOT / '.data' / 'his_ai.db').as_posix()}"

    # providers: order is the fallback chain; a tenant may narrow it
    provider_order: list[str] = Field(default_factory=lambda: ["gemini", "openai", "anthropic"])
    tenant_providers: dict[str, list[str]] = Field(default_factory=dict)
    provider_keys_file: Path | None = None
    gemini_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    gemini_fast_model: str = "gemini-3.5-flash-lite"
    gemini_strong_model: str = "gemini-3.5-flash-lite"
    openai_fast_model: str = "gpt-5-mini"
    openai_strong_model: str = "gpt-5"
    anthropic_fast_model: str = "claude-haiku-5-5"
    anthropic_strong_model: str = "claude-sonnet-5-5"

    mask_identifiers: bool = True
    request_timeout_seconds: float = 30.0
    # a model on the hospital's own computer is far slower; HIS's delegated token lasts 5 minutes
    local_timeout_seconds: float = 240.0
    max_tool_calls: int = 8
    max_model_requests: int = 8
    # a question costs about 7,000 tokens: about 140 questions per user and 700 per hospital a day
    tenant_daily_tokens: int = 5_000_000
    user_daily_tokens: int = 1_000_000
    # a saved chat reopened the same day still has its context
    state_ttl_seconds: int = 86_400
    audit_retention_days: int = Field(default=90, ge=1)
    # OTLP/HTTP collector, e.g. http://127.0.0.1:4318. Empty: no monitoring data is sent
    otel_endpoint: str | None = None
    admin_key: SecretStr | None = None

    # providers set up from the AI Admin screen
    provider_store_file: Path = ROOT / ".data" / "providers.json"
    provider_store_key_file: Path = ROOT / ".secrets" / "provider_store.key"


@lru_cache
def get_settings() -> Settings:
    return Settings()

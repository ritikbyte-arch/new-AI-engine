"""Provider layer: tiers from config, fallback only across providers approved for the tenant."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.settings import ModelSettings

from app.core.settings import Settings
from app.providers.store import CLOUD, Chosen

Tier = Literal["fast", "strong"]
PROVIDERS = ("gemini", "openai", "anthropic")


class NoProvider(Exception):
    pass


@lru_cache
def _file_keys(path: Path) -> dict[str, str]:
    return {k: v for k, v in dotenv_values(path).items() if k.endswith("_API_KEY") and v}


def api_key(settings: Settings, provider: str) -> str | None:
    secret = getattr(settings, f"{provider}_api_key")
    if secret:
        return str(secret.get_secret_value())
    if settings.provider_keys_file:
        return _file_keys(settings.provider_keys_file).get(f"{provider.upper()}_API_KEY")
    return None


def approved(settings: Settings, hosp_id: int) -> list[str]:
    allowed = settings.tenant_providers.get(str(hosp_id), settings.provider_order)
    return [p for p in settings.provider_order if p in allowed and p in PROVIDERS and api_key(settings, p)]


def _build(settings: Settings, provider: str, tier: Tier) -> Model:
    name: str = getattr(settings, f"{provider}_{tier}_model")
    key = api_key(settings, provider)
    if provider == "gemini":
        from google.genai.types import HttpRetryOptions
        from pydantic_ai.models.google import GoogleModel
        from pydantic_ai.providers.google import GoogleProvider

        # "high demand" 503s are short; quota errors (429) are not retried
        retry = HttpRetryOptions(attempts=3, initial_delay=1.0, max_delay=4.0, http_status_codes=[503])
        return GoogleModel(name, provider=GoogleProvider(api_key=key, retry_options=retry))
    if provider == "openai":
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        return OpenAIChatModel(name, provider=OpenAIProvider(api_key=key))
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

    return AnthropicModel(name, provider=AnthropicProvider(api_key=key))


def _chosen(chosen: Chosen) -> Model:
    if chosen.provider == "anthropic":
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        return AnthropicModel(chosen.model, provider=AnthropicProvider(api_key=chosen.key))
    if chosen.provider == "gemini":
        from pydantic_ai.models.google import GoogleModel
        from pydantic_ai.providers.google import GoogleProvider

        return GoogleModel(chosen.model, provider=GoogleProvider(api_key=chosen.key))
    # OpenAI, Groq and local servers (Ollama, vLLM) all speak the OpenAI protocol
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    base = chosen.base_url or CLOUD.get(chosen.provider)
    key = chosen.key or "not-needed"
    return OpenAIChatModel(chosen.model, provider=OpenAIProvider(base_url=base, api_key=key))


def build_model(
    settings: Settings, hosp_id: int, tier: Tier = "strong", chosen: Chosen | None = None
) -> Model:
    if chosen:  # the administrator's choice is the only approved one: no fallback
        return _chosen(chosen)
    names = approved(settings, hosp_id)
    if not names:
        raise NoProvider("No approved LLM provider has an API key")
    models = [_build(settings, p, tier) for p in names]
    return models[0] if len(models) == 1 else FallbackModel(models[0], *models[1:])


# a modest computer, or a shared trial service running reasoning models
SLOW = ("local", "nvidia")


def seconds_to_answer(settings: Settings, chosen: Chosen | None) -> float:
    if chosen and chosen.provider in SLOW:
        return settings.local_timeout_seconds
    return settings.request_timeout_seconds


def model_settings(settings: Settings, chosen: Chosen | None = None) -> ModelSettings:
    # provider-prefixed keys are ignored by the other providers
    return ModelSettings(  # type: ignore[typeddict-unknown-key]
        # these models may think before they answer, and that counts as output
        max_tokens=4000 if chosen and chosen.provider in SLOW else 1500,
        timeout=seconds_to_answer(settings, chosen),
        anthropic_cache_instructions=True,
        anthropic_cache_tool_definitions=True,
    )

"""Provider-agnostic chat LLM factory configured via LLM_PROVIDER."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from app.config import Settings, get_settings


def get_chat_llm(settings: Settings | None = None) -> BaseChatModel:
    """Create a chat model instance based on LLM_PROVIDER and LLM_MODEL."""
    cfg = settings or get_settings()
    cfg.validate_llm_credentials()

    if cfg.llm_provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=cfg.llm_model,
            google_api_key=cfg.gemini_api_key,
            temperature=cfg.llm_temperature,
        )
    if cfg.llm_provider == "openai":
        model_name = (
            cfg.llm_model
            if not cfg.llm_model.startswith("gemini")
            else "gpt-4o-mini"
        )
        return ChatOpenAI(
            model=model_name,
            api_key=cfg.openai_api_key,
            temperature=cfg.llm_temperature,
        )
    if cfg.llm_provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise ImportError(
                "langchain-anthropic is required when LLM_PROVIDER=anthropic."
            ) from exc
        model_name = (
            cfg.llm_model
            if not cfg.llm_model.startswith("gemini")
            else "claude-3-5-haiku-latest"
        )
        return ChatAnthropic(
            model=model_name,
            api_key=cfg.anthropic_api_key,
            temperature=cfg.llm_temperature,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {cfg.llm_provider}")

from .base import ModelConfig, Provider, request_fingerprint


def get_provider(cfg: ModelConfig) -> Provider:
    if cfg.provider == "anthropic":
        from .anthropic_provider import AnthropicProvider

        return AnthropicProvider(cfg.client_params)
    if cfg.provider == "openai":
        from .openai_provider import OpenAIResponsesProvider

        return OpenAIResponsesProvider(cfg.client_params)
    if cfg.provider == "openai_chat":
        from .openai_provider import OpenAIChatProvider

        return OpenAIChatProvider(cfg.client_params)
    if cfg.provider == "mock":
        from .mock import MockProvider

        return MockProvider(cfg.client_params)
    if cfg.provider == "replay":
        from .replay import ReplayProvider

        return ReplayProvider(cfg.client_params)
    raise ValueError(f"Unknown provider '{cfg.provider}'")


__all__ = ["ModelConfig", "Provider", "get_provider", "request_fingerprint"]

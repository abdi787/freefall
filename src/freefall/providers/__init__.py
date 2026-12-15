"""Provider registry: "vendor:model" -> Provider instance (lazy imports)."""
from __future__ import annotations

import importlib
import inspect
from typing import Any

from ..config import Config, split_spec
from .base import Frame, Message, Provider, ProviderError, StreamTiming, ToolSpec

__all__ = ["get_provider", "VENDORS", "Provider", "Message", "Frame", "ToolSpec", "StreamTiming", "ProviderError"]

# vendor alias -> module name inside freefall.providers
VENDORS: dict[str, str] = {
    "openai": "openai_responses",
    "openai-responses": "openai_responses",
    "openai-realtime": "openai_realtime",
    "realtime": "openai_realtime",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "gemini": "gemini",
    "google": "gemini",
    "gemini-live": "gemini_live",
    "gemini-computer-use": "gemini_computer_use",
    "openrouter": "openrouter",
    "fireworks": "openai_compatible",
    "groq": "openai_compatible",
    "deepseek": "openai_compatible",
    "openai-compatible": "openai_compatible",
    "ollama": "openai_compatible",
    "lmstudio": "openai_compatible",
    "vllm": "openai_compatible",
    "chatgpt": "chatgpt",
    "codex": "chatgpt",
    "fake": "fake",
}


def instantiate(module: Any, suffix: str, rest: str, config: Config, **extra: Any) -> Any:
    """Call module.create(rest, config) or fall back to a `*<suffix>` class."""
    create = getattr(module, "create", None)
    if callable(create):
        return create(rest, config, **extra) if extra else create(rest, config)
    for _, cls in inspect.getmembers(module, inspect.isclass):
        if cls.__module__ == module.__name__ and cls.__name__.endswith(suffix):
            params = inspect.signature(cls).parameters
            kwargs: dict[str, Any] = {}
            if "model" in params:
                kwargs["model"] = rest
            if "config" in params:
                kwargs["config"] = config
            kwargs.update({k: v for k, v in extra.items() if k in params})
            return cls(**kwargs)
    raise ValueError(f"{module.__name__} has no create() or *{suffix} class")


def get_provider(spec: str, config: Config | None = None) -> Provider:
    config = config or Config()
    vendor, model = split_spec(spec)
    mod_name = VENDORS.get(vendor)
    if mod_name is None:
        raise ValueError(f"unknown provider vendor {vendor!r}; known: {', '.join(sorted(VENDORS))}")
    if not model and vendor not in ("fake", "chatgpt", "codex"):  # chatgpt: = Codex's default model
        raise ValueError(f"provider spec {spec!r} needs a model, e.g. {vendor}:<model>")
    try:
        module = importlib.import_module(f"{__name__}.{mod_name}")
    except ModuleNotFoundError as exc:
        raise ValueError(f"provider {vendor!r} is not available in this build ({exc.name})") from exc
    extra = {"vendor": vendor} if mod_name == "openai_compatible" else {}
    return instantiate(module, "Provider", model, config, **extra)


class FallbackProvider:
    """Cross-vendor failover wrapper: tries providers in order on 402/412/429/502/503/504/timeout."""

    supports_images = True
    supports_audio_in = False

    def __init__(self, providers: list[Provider]):
        self.providers = list(providers)
        self.active = self.providers[0]
        self.name = self.active.name
        self.coordinate_space = getattr(self.active, "coordinate_space", "pixels")
        self.timing = getattr(self.active, "timing", StreamTiming())

    async def stream(self, messages, *, images=(), tools=(), max_tokens: int = 800):
        last_exc: Exception | None = None
        for idx, p in enumerate(self.providers):
            self.active = p
            self.name = p.name
            yielded = False
            try:
                async for chunk in p.stream(messages, images=images, tools=tools, max_tokens=max_tokens):
                    yielded = True
                    self.timing = getattr(p, "timing", self.timing)
                    yield chunk
                self.timing = getattr(p, "timing", self.timing)
                return
            except Exception as exc:
                last_exc = exc
                err_s = str(exc)
                retryable = (
                    not yielded
                    and idx + 1 < len(self.providers)
                    and (
                        isinstance(exc, TimeoutError)
                        or any(code in err_s for code in ("HTTP 402", "HTTP 412", "HTTP 429", "HTTP 502", "HTTP 503", "HTTP 504"))
                    )
                )
                if retryable:
                    continue
                raise
        if last_exc is not None:
            raise last_exc

"""OpenAI-compatible Chat Completions streaming: DeepSeek, Fireworks, Groq, Ollama,
LM Studio, vLLM, or any server that speaks /v1/chat/completions. OpenRouter subclasses this."""
from __future__ import annotations

import asyncio
from typing import AsyncIterator, Sequence

from ..commands import model_space
from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec


def build_payload(
    model: str,
    messages: list[Message],
    images: Sequence[Frame],
    max_tokens: int,
    *,
    reasoning_effort: str | None = None,
    thinking: dict | None = None,
) -> dict:
    out: list[dict] = [{"role": m.role, "content": m.content} for m in messages]
    if images:
        if not out or out[-1]["role"] != "user":
            out.append({"role": "user", "content": ""})
        text = out[-1]["content"]
        parts: list[dict] = [{"type": "image_url", "image_url": {"url": f.data_url()}} for f in images]
        if text:
            parts.append({"type": "text", "text": text})
        out[-1]["content"] = parts
    payload: dict = {
        "model": model,
        "messages": out,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.15,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if thinking is not None:
        payload["thinking"] = thinking
    return payload


class OpenAICompatibleProvider:
    supports_images = True
    supports_audio_in = False
    vendor = "openai-compatible"

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str,
        vendor: str | None = None,
        *,
        reasoning_effort: str | None | bool = "auto",
        fallback_models: Sequence[str] = (),
    ):
        if vendor:
            self.vendor = vendor
        self.model = model
        self.name = f"{self.vendor}:{model}"
        self._key = api_key
        self.base_url = base_url
        self.timing = StreamTiming()
        # Fireworks & Groq thinking VLMs (Kimi K3.1, DeepSeek V4.1, Qwen3.8/Qwen4) default
        # to long reasoning_content unless reasoning_effort="none" is passed; DeepSeek's
        # native API disables thinking via thinking={"type": "disabled"}.
        is_deepseek = self.vendor == "deepseek" or "api.deepseek.com" in (base_url or "")
        if reasoning_effort == "auto":
            is_fast_reasoning = (
                self.vendor == "fireworks"
                or "fireworks.ai" in (base_url or "")
                or (self.vendor == "groq" and "qwen" in model.lower())
            )
            self.reasoning_effort: str | None = "none" if is_fast_reasoning else None
            self.thinking: dict | None = {"type": "disabled"} if is_deepseek else None
        else:
            self.reasoning_effort = reasoning_effort if isinstance(reasoning_effort, str) else None
            self.thinking = None
        self.fallback_models = [m for m in fallback_models if m and m != model]
        # One endpoint, many vendors' models: Gemini models (e.g. OpenRouter's
        # google/gemini-*) point on a 0-1000 grid, the rest in pixels.
        self.coordinate_space = model_space(model)

    def headers(self) -> dict[str, str]:
        h = {"content-type": "application/json"}
        if self._key:
            h["authorization"] = f"Bearer {self._key}"
        return h

    def payload(
        self,
        messages: list[Message],
        images: Sequence[Frame],
        max_tokens: int,
        *,
        model: str | None = None,
        reasoning_effort: str | None = None,
        thinking: dict | None = None,
    ) -> dict:
        return build_payload(
            model or self.model,
            messages,
            images,
            max_tokens,
            reasoning_effort=reasoning_effort,
            thinking=thinking,
        )

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        if not self.base_url:
            raise ProviderError(f"no base URL for {self.vendor}")
        candidates = [self.model, *self.fallback_models]
        idx = 0
        effort = self.reasoning_effort
        thinking = self.thinking
        retried_backoff = False
        while True:
            cur_model = candidates[idx]
            self.timing = StreamTiming()
            yielded = False
            try:
                async for ev in sse_json(
                    f"{self.base_url}/chat/completions",
                    headers=self.headers(),
                    payload=self.payload(
                        messages,
                        images,
                        max_tokens,
                        model=cur_model,
                        reasoning_effort=effort,
                        thinking=thinking,
                    ),
                    timing=self.timing,
                    base_url=self.base_url,
                ):
                    if "error" in ev:
                        err = ev["error"]
                        msg = err.get("message", "") if isinstance(err, dict) else str(err)
                        raise ProviderError(f"{self.vendor} error: {msg[:200]}")
                    for choice in ev.get("choices") or []:
                        text = (choice.get("delta") or {}).get("content")
                        if text:
                            self.timing.mark_token()
                            yielded = True
                            yield text
                    usage = ev.get("usage")
                    if usage:
                        self.timing.input_tokens = usage.get("prompt_tokens")
                        self.timing.output_tokens = usage.get("completion_tokens")
            except ProviderError as exc:
                err_s = str(exc)
                if (effort is not None or thinking is not None) and not yielded and "HTTP 400" in err_s:
                    effort = None
                    thinking = None
                    if idx == 0:
                        self.reasoning_effort = None
                        self.thinking = None
                    continue
                if not yielded and ("HTTP 429" in err_s or "HTTP 503" in err_s):
                    if idx + 1 < len(candidates):
                        idx += 1
                        continue
                    if not retried_backoff and self.fallback_models:
                        retried_backoff = True
                        idx = 0
                        await asyncio.sleep(0.6)
                        continue
                raise
            self.timing.mark_done()
            return


def create(model: str, config, vendor: str = "openai-compatible") -> OpenAICompatibleProvider:
    key_vendor = vendor if vendor in config.key_envs else "openai-compatible"
    return OpenAICompatibleProvider(
        model,
        config.api_key(key_vendor),
        config.base_url(vendor),
        vendor=vendor,
        fallback_models=getattr(config, "fallback_models", ()),
    )

"""Google Gemini `streamGenerateContent` (SSE) over httpx."""
from __future__ import annotations

import asyncio
import re
from typing import AsyncIterator, Sequence

from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec


def default_thinking(model: str) -> dict | None:
    """Lowest-latency thinking setting for a control loop.

    Gemini 2.x Flash takes `thinkingBudget: 0`; Gemini 3.0-3.7 Flash accepts
    `thinkingLevel: "minimal"`, while Gemini 3.8+ Flash rejects it.
    Gemini 4 models (Hydrogen/Neon/Carbon) default to `high` thinking, so
    `thinkingLevel: "low"` keeps UI control loops fast. Pro models keep defaults.
    """
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?", model)
    major = int(m.group(1)) if m else 2
    minor = int(m.group(2)) if m and m.group(2) else 0
    if major >= 4:
        return {"thinkingLevel": "low"}
    if "flash" not in model:
        return None
    if major < 3:
        return {"thinkingBudget": 0}
    if major == 3 and minor >= 8:
        return None
    if major == 3 and minor >= 5 and "lite" not in model:
        return {"thinkingLevel": "low"}
    return {"thinkingLevel": "minimal"}


def build_payload(messages: list[Message], images: Sequence[Frame], max_tokens: int, thinking: dict | None) -> dict:
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    contents: list[dict] = []
    for m in messages:
        if m.role == "system":
            continue
        role = "model" if m.role == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": m.content}]})
    if images:
        if not contents or contents[-1]["role"] != "user":
            contents.append({"role": "user", "parts": []})
        parts = [{"inline_data": {"mime_type": f.mime, "data": f.b64()}} for f in images]
        contents[-1]["parts"] = parts + contents[-1]["parts"]
    gen: dict = {"maxOutputTokens": max_tokens, "temperature": 0.2}
    if thinking:
        gen["thinkingConfig"] = dict(thinking)
    payload: dict = {"contents": contents, "generationConfig": gen}
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    return payload


class GeminiProvider:
    supports_images = True
    supports_audio_in = True  # via inline audio parts; the MVP streams text only
    # Gemini writes points on a 0-1000 grid whatever the prompt asks; the brain
    # converts them to the frame's pixels (commands.grid_to_frame).
    coordinate_space = "norm1000"

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str,
        thinking: dict | None | str = "auto",
        fallback_models: Sequence[str] = (),
    ):
        self.model = model.removeprefix("models/")
        self.name = f"gemini:{self.model}"
        self._key = api_key
        self.base_url = base_url
        # Flash models think by default; for a control loop latency matters more.
        self.thinking = default_thinking(self.model) if thinking == "auto" else thinking
        self._auto_thinking = thinking == "auto"
        self.fallback_models = [m.removeprefix("models/") for m in fallback_models if m and m.removeprefix("models/") != self.model]
        self.timing = StreamTiming()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        if not self._key:
            raise ProviderError("no Gemini API key (set GEMINI_API_KEY)")
        headers = {"x-goog-api-key": self._key, "content-type": "application/json"}
        candidates = [self.model, *self.fallback_models]
        idx = 0
        thinking = self.thinking
        retried_backoff = False
        while True:
            cur_model = candidates[idx]
            url = f"{self.base_url}/models/{cur_model}:streamGenerateContent?alt=sse"
            self.timing = StreamTiming()
            payload = build_payload(messages, images, max_tokens, thinking)
            yielded = False
            try:
                async for ev in sse_json(url, headers=headers, payload=payload, timing=self.timing, base_url=self.base_url):
                    if "error" in ev:
                        raise ProviderError(f"Gemini error: {ev['error'].get('status', 'unknown')}")
                    for cand in ev.get("candidates", []):
                        for part in cand.get("content", {}).get("parts", []):
                            text = part.get("text")
                            if text and not part.get("thought"):
                                self.timing.mark_token()
                                yielded = True
                                yield text
                    usage = ev.get("usageMetadata")
                    if usage:
                        self.timing.input_tokens = usage.get("promptTokenCount")
                        self.timing.output_tokens = usage.get("candidatesTokenCount")
            except ProviderError as exc:
                err_s = str(exc)
                # Some models reject a thinking setting with HTTP 400; drop it once and retry.
                if thinking and not yielded and "HTTP 400" in err_s:
                    thinking = None
                    if idx == 0:
                        self.thinking = None
                    continue
                # On rate-limit (429) or transient overload (503), fail over across fallback_models
                # before surfacing an error so long UI tasks don't abort mid-run.
                if not yielded and ("HTTP 429" in err_s or "HTTP 503" in err_s):
                    if idx + 1 < len(candidates):
                        idx += 1
                        thinking = default_thinking(candidates[idx]) if self._auto_thinking else self.thinking
                        continue
                    if not retried_backoff and self.fallback_models:
                        retried_backoff = True
                        idx = 0
                        thinking = self.thinking
                        await asyncio.sleep(0.8)
                        continue
                raise
            self.timing.mark_done()
            return


def create(model: str, config) -> GeminiProvider:
    return GeminiProvider(
        model,
        config.api_key("gemini"),
        config.base_url("gemini"),
        fallback_models=getattr(config, "fallback_models", ()),
    )

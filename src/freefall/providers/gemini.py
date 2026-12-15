"""Google Gemini `streamGenerateContent` (SSE) over httpx."""
from __future__ import annotations

import asyncio
import re
from typing import AsyncIterator, Sequence

from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec


def default_thinking(model: str) -> dict | None:
    """Lowest-latency thinking setting for a control loop.

    Gemini 2.x Flash takes `thinkingBudget: 0`; Gemini 3.x Flash-Lite takes
    `thinkingLevel: "minimal"`; Gemini 3.5 Flash and Gemini 4 models (hydrogen/
    neon) take `thinkingLevel: "low"`.
    """
    ml = model.lower()
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?", ml)
    major = int(m.group(1)) if m else 2
    minor = int(m.group(2)) if (m and m.group(2)) else 0
    if major >= 4:
        return {"thinkingLevel": "low"}
    if "flash" not in ml:
        return None
    if major < 3:
        return {"thinkingBudget": 0}
    if "lite" in ml:
        return {"thinkingLevel": "minimal"}
    if major == 3 and minor >= 5:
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
        *,
        fallback_models: Sequence[str] = (),
    ):
        self.model = model.removeprefix("models/")
        self.name = f"gemini:{self.model}"
        self._key = api_key
        self.base_url = base_url
        self._thinking_mode = thinking
        # Flash models think by default; for a control loop latency matters more.
        self.thinking = default_thinking(self.model) if thinking == "auto" else thinking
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
        cur_thinking = self.thinking
        retried_backoff = False
        while True:
            cur_model = candidates[idx]
            url = f"{self.base_url}/models/{cur_model}:streamGenerateContent?alt=sse"
            self.timing = StreamTiming()
            payload = build_payload(messages, images, max_tokens, cur_thinking)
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
                if cur_thinking and not yielded and "HTTP 400" in err_s:
                    cur_thinking = None
                    if idx == 0:
                        self.thinking = None
                    continue
                if not yielded and ("HTTP 429" in err_s or "HTTP 503" in err_s):
                    if idx + 1 < len(candidates):
                        idx += 1
                        cur_thinking = default_thinking(candidates[idx]) if self._thinking_mode == "auto" else self._thinking_mode
                        continue
                    if not retried_backoff and self.fallback_models:
                        retried_backoff = True
                        idx = 0
                        cur_thinking = self.thinking
                        await asyncio.sleep(0.6)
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

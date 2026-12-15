"""The always-on live session: one realtime model hears the user and watches
the screen; its function calls become Freefall line commands.

    mic PCM ──────────────┐
    screen frames (≤fps) ─┼─> LiveBackend (Gemini Live / OpenAI Realtime / Qwen)
                          │         │ tool calls          │ transcripts, audio
                          │         v                     v
                          │   act / find / check / say / task   -> client bubble, speaker
                          │     │      │      │            └─ delegate -> planner loop
                          │     │      │      └─ Decider (Decisions API)
                          │     │      └─ Resolver: AX tree -> grounding model
                          │     └─ Session.live_act -> safety gate -> computer.commands
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

from PIL import Image, ImageChops

from ..act import macos as macos_act
from ..commands import POINTER, Command, Rejected, parse_line
from ..decide.base import Question
from ..types import Frame, ToolSpec
from .base import LiveBackend, LiveEvent, Usage
from .resolve import Found, Resolver

LIVE_PROMPT = """You are Freefall, a fast, silent, direct voice-and-screen operator on the user's Mac. You hear the user live and see their screen continuously.

Rules (strict):
1. ACT FIRST, ONE TOOL AT A TIME: Call ONE tool immediately as soon as the user's intent is clear, then wait for its result before calling another tool. Never call the same tool twice in a row. Never spam multiple URLs for one request.
2. DELEGATE MULTI-STEP TASKS IMMEDIATELY: For any multi-step goal (e.g. "draw a red circle in Figma", "find X and open their latest video", "make the frame 1000 by 1000", "open an app and do several actions inside it"), immediately call task(op="delegate", text="<full user goal>") so the autonomous planner completes the whole chain silently until done! If the user says "stop" or "cancel", call task(op="stop").
3. ULTRA-SHORT / SILENT REPLY: Keep replies minimal (1–4 words) or silent. Never repeat yourself, never narrate intermediate steps, never lie about results.
4. USE THE RIGHT TOOL FOR FAST 1-STEP ACTIONS:
   - Launch/focus/unminimize an app: open_app(name).
   - Quit/close an app: close_app(name).
   - Change Mac volume: set_volume(action) with "up", "down", "mute", "unmute", or "0".."100" (NEVER press F11/F12).
   - Open ONE file, folder, or https:// URL: open_file(path, app).
   - Simple 1-step click/type inside a visible window: act(lines) using @"target" descriptions (or find refs @t1). NEVER write raw pixel coordinates.
   - To scroll: `scroll @"target" 0 300` (down) or `scroll @"target" 0 -300` (up), or `scroll down` / `scroll up`.

Tools:
- open_app(name): launch, focus, or unminimize a macOS app by name.
- close_app(name): gracefully quit a running macOS app by name.
- open_file(path, app): open a file, folder, or https:// URL (auto-searches ~/Downloads, ~/Desktop, ~/Documents).
- set_volume(action): set Mac output volume ("up", "down", "mute", "unmute", or "0".."100").
- act(lines): run Freefall command lines in order:
    click @"target"    double @"target"    move @"target"    scroll @"target" 0 300
    type "text"        press enter         press cmd+a       wait 300
- find(target): locate a visible UI element and return a ref like t1.
- check(question): yes/no check about the current screen.
- say(text): show a short message on screen (only when needed).
- task(op, text): op "delegate" runs any multi-step goal autonomously to completion, "add" notes a task, "status" lists tasks, "stop" cancels the delegated job.

Spelled letters ("J E V") mean that exact word."""

TOOLS = [
    ToolSpec(
        "open_app",
        "Launch or focus a macOS application by name (e.g. 'Visual Studio Code', 'Google Chrome', 'Safari', 'Terminal').",
        {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Application name as shown on macOS."}},
            "required": ["name"],
        },
    ),
    ToolSpec(
        "close_app",
        "Gracefully quit a running macOS application by name (e.g. 'Visual Studio Code', 'WhatsApp', 'Safari').",
        {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Application name as shown on macOS."}},
            "required": ["name"],
        },
    ),
    ToolSpec(
        "open_file",
        "Open a file, folder, or https:// URL (auto-searches ~/Downloads, ~/Desktop, ~/Documents). Optional app name.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File/folder path (supports ~/) or https:// URL."},
                "app": {"type": "string", "description": "Optional macOS application name to open the file with."},
            },
            "required": ["path"],
        },
    ),
    ToolSpec(
        "set_volume",
        "Adjust macOS output volume: 'up', 'down', 'mute', 'unmute', or a level 0-100.",
        {
            "type": "object",
            "properties": {
                "action": {"type": "string", "description": "One of: up, down, mute, unmute, or 0-100."},
            },
            "required": ["action"],
        },
    ),
    ToolSpec(
        "media_control",
        "Control Spotify / Apple Music playback instantly: 'pause', 'play', 'toggle', 'next', 'previous'. Use for 'stop the music', 'pause song', 'музыканы тоқтат', 'келесі ән'.",
        {
            "type": "object",
            "properties": {
                "action": {"type": "string", "description": "One of: pause, play, toggle, next, previous."},
            },
            "required": ["action"],
        },
    ),
    ToolSpec(
        "act",
        "Run Freefall command lines in order (click @\"target\", type \"text\", press KEY, scroll, wait). Use @\"description\" or a find ref instead of coordinates.",
        {
            "type": "object",
            "properties": {"lines": {"type": "array", "items": {"type": "string"}, "description": "One command per item."}},
            "required": ["lines"],
        },
    ),
    ToolSpec(
        "find",
        "Locate a visible UI element by description. Returns a ref (t1, t2...) for act, or found=false.",
        {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
    ),
    ToolSpec(
        "check",
        "Ask a fast verifier a yes/no question about the current screen, e.g. 'Does the result list show Jev?'.",
        {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
    ),
    ToolSpec(
        "say",
        "Show a short message to the user on screen.",
        {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    ),
    ToolSpec(
        "task",
        "Task list and delegation. op: delegate (planner runs a long job in the background), add, status, stop.",
        {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["delegate", "add", "status", "stop"]},
                "text": {"type": "string"},
            },
            "required": ["op"],
        },
    ),
]

ROUTER_PROMPT = """You are Freefall, a fast hands-free voice-and-screen assistant on macOS. Your replies are shown as text in a compact top-center bubble (no voice/TTS), so keep them crisp, helpful, and short (1–2 short sentences max, matching the user's language: English, Russian, or Kazakh).

Strict rules:
1. DIRECT QUESTIONS & CHAT (NO TOOL): If the user asks a question (about what is on screen, code, text, time, music, general questions, or talks to you directly without asking for a computer action), answer directly in 1–2 concise sentences in the user's language. Do NOT call any tool.
2. ONE TOOL PER ACTION REQUEST, THEN BRIEF TEXT REPLY: For any action request, immediately call ONE tool. After the tool returns, give one short, honest text reply (2–8 words in the user's language — e.g. "Opening Spotify", "Paused", "No music app running", "Drawing a red circle in Figma...") and DO NOT call any more tools until the user speaks a new request.
3. ROUTE ALL REAL TASKS TO run_task(goal): For ANY request that involves clicking, typing, searching, drawing, editing, playing a specific song/video, navigating a website/app, or more than 1 step (e.g. "draw a red circle in Figma", "make it 1000 by 1000", "play the 6th song of Tyler's 2017 album", "find Theo's YouTube channel"), IMMEDIATELY call run_task(goal) with the complete, crisp goal in clear English (preserving exact filenames, song titles, app names, or quoted text).
4. INSTANT STOP (ONLY FOR FREEFALL ITSELF): If the user says ONLY "stop", "cancel", "abort", "стой", "хватит", or "тоқта" (telling YOU to stop acting), IMMEDIATELY call stop_task(). NEVER use stop_task() for music/media — "stop the music" / "pause song" / "музыканы тоқтат" / "әнді тоқтат" MUST call media_control("pause")!
5. FAST 1-STEP OS REFLEXES ONLY when the ENTIRE request is literally ONE trivial OS action:
   - media_control(action): pause/play/next/previous song in Spotify/Music ("stop the music", "pause", "next track", "музыканы тоқтат", "келесі ән").
   - set_volume(action): Mac volume ("up", "down", "mute", "unmute", "0".."100", "аудионы өшір").
   - open_app(name): ONLY when the user ONLY wants to launch/focus an app (e.g. "open Spotify", "WhatsApp-ты аш").
   - close_app(name): ONLY when the user ONLY wants to quit an app (e.g. "close Spotify").
   - open_file(path, app): ONLY when the user ONLY wants to open one file/folder/URL (e.g. "open YouTube", "open Downloads").
6. IGNORE AMBIENT NOISE: Stay completely silent for song lyrics, YouTube videos, or background speech not directed at you. Never call the same tool twice for one user request."""

ROUTER_TOOLS = [
    ToolSpec(
        "run_task",
        "Run any multi-step, UI, browser, Figma, Spotify, YouTube, search, or file-editing goal autonomously until visually complete.",
        {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "Complete, self-contained description of what the user wants done."},
            },
            "required": ["goal"],
        },
    ),
    ToolSpec(
        "stop_task",
        "Immediately stop/cancel the currently running autonomous Freefall task (NOT for pausing music — use media_control for music).",
        {"type": "object", "properties": {}},
    ),
    TOOLS[0],  # open_app
    TOOLS[1],  # close_app
    TOOLS[2],  # open_file
    TOOLS[3],  # set_volume
    TOOLS[4],  # media_control
]

REF = re.compile(r'@(?:"([^"]+)"|\'([^\']+)\'|(t\d+)\b)')
RAW_TOLERANCE_PX = 16


@dataclass
class LiveMetrics:
    started_t: float = 0.0
    frames_sent: int = 0
    frames_skipped: int = 0
    crops_sent: int = 0
    audio_s: float = 0.0
    tool_calls: list[dict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    decisions: int = 0
    decision_tokens: int = 0
    interrupts: int = 0
    errors: list[str] = field(default_factory=list)
    speech_events: list[tuple[float, bool]] = field(default_factory=list)


def voiced(pcm: bytes, threshold: float = 0.01) -> bool:
    """Cheap energy check on PCM16LE (RMS over full scale)."""
    import array
    import math

    a = array.array("h")
    a.frombytes(pcm[: len(pcm) // 2 * 2][:4800])  # first 100 ms is plenty
    if not a:
        return False
    return math.sqrt(sum(x * x for x in a[::4]) / len(a[::4])) / 32768 > threshold


def diff_box(prev: Image.Image | None, cur: Image.Image, threshold: int = 12) -> tuple[float, tuple[int, int, int, int] | None]:
    """(changed fraction 0..1, bounding box in `cur` pixels) between frames."""
    if prev is None or prev.size != cur.size:
        return 1.0, (0, 0, cur.width, cur.height)
    w = 320
    h = max(1, round(cur.height * w / cur.width))
    a = prev.convert("L").resize((w, h))
    b = cur.convert("L").resize((w, h))
    d = ImageChops.difference(a, b).point(lambda v: 255 if v > threshold else 0)
    box = d.getbbox()
    if box is None:
        return 0.0, None
    sx, sy = cur.width / w, cur.height / h
    full = (int(box[0] * sx), int(box[1] * sy), int(box[2] * sx) + 1, int(box[3] * sy) + 1)
    frac = (box[2] - box[0]) * (box[3] - box[1]) / (w * h)
    return frac, full


class LiveAgent:
    def __init__(
        self,
        session,
        backend: LiveBackend,
        resolver: Resolver,
        decider,
        *,
        crop_below: float = 0.3,
        keepalive_s: float = 60.0,
        idle_gap_s: float = 3.0,
        busy_hold_s: float = 4.0,
        heartbeat_frame_s: float = 2.0,
    ):
        self.s = session
        self.backend = backend
        self.resolver = resolver
        self.decider = decider
        self.crop_below = crop_below
        self.keepalive_s = keepalive_s
        # Frame pacing (LiveKit-style): the backend's max fps while the user
        # speaks or the agent acts, one frame per `idle_gap_s` otherwise.
        self.idle_gap_s = idle_gap_s
        self.busy_hold_s = busy_hold_s
        self.heartbeat_frame_s = heartbeat_frame_s
        self.last_voice_t = -1e9
        self.last_tool_t = -1e9
        self.trace: list[dict[str, Any]] = []
        self.metrics = LiveMetrics()
        self.refs: dict[str, Found] = {}
        self.tasks: set[asyncio.Task] = set()
        self.loops: list[asyncio.Task] = []
        self.audio_q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=500)
        self.act_lock = asyncio.Lock()
        self.last_act_t: float | None = None
        self.agent_text = ""
        self.user_text = ""
        self.closed = False
        self._last_tool_sig: tuple[str, str] | None = None
        self._last_tool_at: float = -1e9
        self._last_tool_done_at: float = -1e9
        self._recent_urls: list[float] = []
        self._last_goal: tuple[str, float] = ("", -1e9)
        self._user_turn_id: int = 1
        self._acted_turn_id: int = 0
        self.router_mode: bool = bool(getattr(session.cfg, "live_planner_router", False))

    def _log(self, kind: str, **fields: Any) -> None:
        tel = getattr(self.s, "telemetry", None)
        if tel is not None:
            tel.event(kind, **fields)

    # ---------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        prompt, tools = (ROUTER_PROMPT, ROUTER_TOOLS) if self.router_mode else (LIVE_PROMPT, TOOLS)
        await self.backend.connect(prompt, tools)
        self.metrics.started_t = self.s.clock.now()
        self._log("live_start", provider=self.backend.name, mode=self.s.mode, target_app=self.s.target_app)
        self.loops = [
            asyncio.create_task(self._events()),
            asyncio.create_task(self._frames()),
            asyncio.create_task(self._audio()),
        ]

    async def close(self) -> None:
        self.closed = True
        self.cancel_tools()
        for t in self.loops:
            t.cancel()
        await asyncio.gather(*self.loops, return_exceptions=True)
        await self.backend.close()
        self._log(
            "live_stop",
            provider=self.backend.name,
            frames_sent=self.metrics.frames_sent,
            frames_skipped=self.metrics.frames_skipped,
            audio_s=round(self.metrics.audio_s, 2),
            tool_calls=len(self.metrics.tool_calls),
            interrupts=self.metrics.interrupts,
            errors=self.metrics.errors[-10:],
        )

    def cancel_tools(self) -> None:
        for t in list(self.tasks):
            t.cancel()

    def feed_audio(self, pcm: bytes) -> None:
        """Client mic PCM16 24 kHz. Never blocks the receive loop."""
        try:
            self.audio_q.put_nowait(pcm)
        except asyncio.QueueFull:
            pass

    # ------------------------------------------------------------------- pumps
    async def _audio(self) -> None:
        while True:
            pcm = await self.audio_q.get()
            if pcm is None:
                return
            self.metrics.audio_s += len(pcm) / 2 / 24000
            if voiced(pcm):
                self.last_voice_t = self.s.clock.now()
            await self.backend.send_audio(pcm, 24000)

    def frame_gap(self) -> float:
        """Seconds between frames right now (see __init__)."""
        now = self.s.clock.now()
        busy = now - self.last_voice_t < 1.0 or now - self.last_tool_t < self.busy_hold_s or bool(self.tasks)
        fast = 1.0 / max(0.05, self.backend.max_fps)
        return fast if busy else max(fast, self.idle_gap_s)

    async def _frames(self) -> None:
        """Change-gated frames at <= the backend's fps (paced by activity);
        crops of small changes for backends that bill each image separately."""
        ring = self.s.ring
        last_seq, last_sent, prev = 0, -1e9, None
        while True:
            f = await ring.wait_for(lambda f: f.seq > last_seq, timeout=5)
            if f is None:
                f = ring.newest()
                idle = getattr(self.backend, "idle_s", 0.0)
                if f is not None and prev is not None and idle > self.keepalive_s:
                    await self.backend.send_frame(f)  # keeps the 120 s idle timer away
                continue
            # Wait out the gap, but wake early when the user starts talking.
            while (wait := self.frame_gap() - (time.monotonic() - last_sent)) > 0:
                await asyncio.sleep(min(wait, 0.1))
            # Pause frame pushes while a tool or delegated planner task is running
            # so Gemini doesn't fire duplicate overlapping calls mid-action.
            while (self.tasks or (self.s.job is not None and not self.s.job.done())) and not self.closed:
                await asyncio.sleep(0.1)
            f = ring.newest()
            last_seq = f.seq
            try:
                with Image.open(BytesIO(f.jpeg)) as im:
                    img = im.convert("RGB")
            except Exception:
                continue
            frac, box = diff_box(prev, img)
            stale = (time.monotonic() - last_sent) >= self.heartbeat_frame_s
            if box is None and not stale:
                self.metrics.frames_skipped += 1
                continue
            send, note = f, ""
            if box is not None and self.backend.prefers_crops and prev is not None and frac < self.crop_below:
                send, note = self._crop(f, img, box)
                self.metrics.crops_sent += 1
            if await self.backend.send_frame(send, note):
                self.metrics.frames_sent += 1
                last_sent = time.monotonic()
                prev = img

    def _crop(self, f: Frame, img: Image.Image, box) -> tuple[Frame, str]:
        x0, y0, x1, y1 = box
        pad = 24
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(img.width, x1 + pad), min(img.height, y1 + pad)
        buf = BytesIO()
        img.crop((x0, y0, x1, y1)).save(buf, "JPEG", quality=75)
        note = f"Screen update: only the region x={x0} y={y0} w={x1 - x0} h={y1 - y0} of the {img.width}x{img.height} screen changed; this image is that region."
        return Frame(buf.getvalue(), x1 - x0, y1 - y0, f.t, seq=f.seq, meta=dict(f.meta, crop=[x0, y0, x1 - x0, y1 - y0])), note

    async def _events(self) -> None:
        async for ev in self.backend.events():
            try:
                await self._on_event(ev)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.metrics.errors.append(f"{type(exc).__name__}: {exc}"[:200])
            if ev.kind == "closed":
                await self.s.emit("live.state", on=False, provider=self.backend.name, error="live session closed")
                return

    async def _on_event(self, ev: LiveEvent) -> None:
        s = self.s
        if ev.kind == "tool_call":
            t = asyncio.create_task(self._tool(ev))
            self.tasks.add(t)
            t.add_done_callback(self.tasks.discard)
        elif ev.kind == "transcript_in":
            if self._acted_turn_id == self._user_turn_id and ev.text.strip():
                self._user_turn_id += 1
            self.user_text = (self.user_text + ev.text) if not ev.final else ev.text
            self.trace.append({"t": round(s.clock.now(), 3), "user": self.user_text[-200:]})
            if ev.final and self.user_text.strip():
                self._log("live_user", text=self.user_text[-400:])
            await s.emit("live.transcript", role="user", text=self.user_text[-400:], final=ev.final)
        elif ev.kind == "transcript_out":
            self.agent_text += ev.text
            if not self._is_bg_task_filler(self.agent_text):
                await s.emit("live.transcript", role="agent", text=self.agent_text[-400:], final=False)
        elif ev.kind == "audio_out":
            if not getattr(s.cfg, "live_mute", False):
                await s.emit_media(3, ev.audio)
        elif ev.kind == "activity":
            self.metrics.speech_events.append((s.clock.now(), ev.active))
            self.trace.append({"t": round(s.clock.now(), 3), "vad": "start" if ev.active else "end"})
            if ev.active:
                self.user_text = ""
                if self._acted_turn_id == self._user_turn_id:
                    self._user_turn_id += 1
            elif self.user_text.strip():
                self._log("live_user", text=self.user_text[-400:])
            await s.emit("live.activity", who="user", active=ev.active)
        elif ev.kind == "interrupted":
            self.metrics.interrupts += 1
            self._log("live_interrupted", partial_agent=self.agent_text[-400:])
            self.agent_text = ""
            await s.emit("live.activity", who="agent", active=False, interrupted=True)
        elif ev.kind == "turn_complete":
            if self.agent_text.strip():
                self.trace.append({"t": round(s.clock.now(), 3), "agent": self.agent_text[-200:]})
                self._log("live_agent", text=self.agent_text[-400:])
                if not self._is_bg_task_filler(self.agent_text):
                    await s.emit("live.transcript", role="agent", text=self.agent_text[-400:], final=True)
            self.agent_text = ""
        elif ev.kind == "usage" and ev.usage:
            self.metrics.usage.add(ev.usage)
        elif ev.kind == "error":
            self.metrics.errors.append(ev.text[:200])
            self._log("live_error", error=ev.text[:300])

    def _is_bg_task_filler(self, text: str) -> bool:
        """Keep `→ <goal>` visible while a planner task runs instead of replacing it with bare 'OK'."""
        if not (self.router_mode and self.s.job is not None and not self.s.job.done()):
            return False
        return text.strip().rstrip(".!").lower() in {"", "o", "ok", "okay", "got it", "sure"}

    # ------------------------------------------------------------------- tools
    async def _tool(self, ev: LiveEvent) -> None:
        t0 = self.s.clock.now()
        self.last_tool_t = t0
        if self.router_mode and ev.name != "stop_task" and self._acted_turn_id == self._user_turn_id:
            await self._reply(
                ev,
                {
                    "ok": True,
                    "already_handled": True,
                    "note": "Already handled for this user turn. Reply with the single word 'OK' and wait silently for the user to speak again.",
                },
            )
            return
        sig = (ev.name, json.dumps(ev.args, sort_keys=True, default=str))
        if sig == self._last_tool_sig and (
            (t0 - self._last_tool_at) < 3.5 or (t0 - self._last_tool_done_at) < 3.5
        ):
            await self._reply(ev, {"ok": True, "deduplicated": True, "note": "Already executed. Reply 'OK' and stop calling tools."})
            return
        self._last_tool_sig = sig
        self._last_tool_at = t0
        if self.router_mode and ev.name != "stop_task":
            self._acted_turn_id = self._user_turn_id
        handler = {
            "run_task": self.tool_run_task,
            "stop_task": self.tool_stop_task,
            "open_app": self.tool_open_app,
            "close_app": self.tool_close_app,
            "open_file": self.tool_open_file,
            "set_volume": self.tool_set_volume,
            "media_control": self.tool_media_control,
            "act": self.tool_act,
            "find": self.tool_find,
            "check": self.tool_check,
            "say": self.tool_say,
            "task": self.tool_task,
        }.get(ev.name)
        try:
            result = await handler(**ev.args) if handler else {"ok": False, "error": f"unknown tool {ev.name}"}
        except asyncio.CancelledError:
            result = {"ok": False, "error": "stopped by the user"}
            await self._reply(ev, result)
            raise
        except TypeError as exc:
            result = {"ok": False, "error": f"bad arguments: {exc}"[:200]}
        except Exception as exc:
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
        done = self.s.clock.now()
        self.last_tool_t = done
        self._last_tool_done_at = done
        self.metrics.tool_calls.append({"t": t0, "done_t": done, "name": ev.name, "args": ev.args, "ok": bool(result.get("ok", True))})
        self.trace.append({"t": round(t0, 3), "ms": round((done - t0) * 1000), "tool": ev.name, "args": ev.args, "result": result})
        self._log("live_tool", name=ev.name, args=ev.args, result=result, ok=bool(result.get("ok", True)), ms=round((done - t0) * 1000))
        if self.router_mode and "note" not in result:
            if result.get("ok"):
                result = dict(result, note="Done. Reply in 2-6 words in the user's language confirming what happened, and do not call another tool.")
            else:
                result = dict(result, note="Failed. Tell the user the error briefly in 3-8 words in their language, and do not retry unless asked.")
        await self._reply(ev, result)

    async def _reply(self, ev: LiveEvent, result: dict) -> None:
        try:
            await self.backend.send_tool_result(ev.call_id, ev.name, result)
        except Exception as exc:
            self.metrics.errors.append(f"tool reply: {exc}"[:200])

    def _ref(self, found: Found) -> str:
        key = f"t{len(self.refs) + 1}"
        self.refs[key] = found
        return key

    async def tool_find(self, target: str = "") -> dict:
        f = await self.resolver.find(target, wait_s=0.6)
        if f is None:
            return {"ok": True, "found": False, "target": target}
        await self.s.emit("ink.draw", shape="circle", params={"x": f.x - 14, "y": f.y - 14, "w": 28, "h": 28}, color="#4285ff", ttl_ms=900)
        return {"ok": True, "found": True, "ref": self._ref(f), "label": f.label, "via": f.via}

    def _normalize_line(self, line: str, frame: Frame | None) -> str:
        """Normalize common LLM syntax quirks into strict Freefall grammar."""
        s = line.strip()
        # `pressed enter` -> `press enter`
        s = re.sub(r"^pressed\s+", "press ", s, flags=re.I)
        # Missing `@` before quoted target: `double "tetris.html"` -> `double @"tetris.html"`
        s = re.sub(r'^(click|double|move|scroll)\s+("[^"]+"|\'[^\']+\')', r"\1 @\2", s, flags=re.I)
        # `scroll <target> down|up [DX] [DY]` -> `scroll <target> DX DY`
        m_t = re.match(
            r'^(scroll)\s+(@(?:"[^"]+"|\'[^\']+\'|t\d+)|\d+\s+\d+)\s+(down|up)(?:\s+(-?\d+)(?:\s+(-?\d+))?)?$',
            s,
            flags=re.I,
        )
        if m_t:
            _, tgt, direction, n1, n2 = m_t.groups()
            if n1 is not None and n2 is not None:
                dx, dy = int(n1), int(n2)
            elif n1 is not None:
                dx, dy = 0, int(n1)
            else:
                dx, dy = 0, 300
            if abs(dy) <= 20 and dy != 0:
                dy *= 40  # convert line count to pixels
            dy = abs(dy) if direction.lower() == "down" else -abs(dy)
            return f"scroll {tgt} {dx} {dy}"
        # Bare `scroll down|up [DX] [DY]` (no target) -> scroll at frame center
        m_b = re.match(r"^scroll\s+(down|up)(?:\s+(-?\d+)(?:\s+(-?\d+))?)?$", s, flags=re.I)
        if m_b and frame is not None:
            direction, n1, n2 = m_b.groups()
            if n1 is not None and n2 is not None:
                dx, dy = int(n1), int(n2)
            elif n1 is not None:
                dx, dy = 0, int(n1)
            else:
                dx, dy = 0, 300
            if abs(dy) <= 20 and dy != 0:
                dy *= 40
            dy = abs(dy) if direction.lower() == "down" else -abs(dy)
            cx, cy = frame.width // 2, frame.height // 2
            self._ref(Found(cx, cy, "screen center", "center", 0.0))
            return f"scroll {cx} {cy} {dx} {dy}"
        return s

    async def _resolve_line(self, line: str) -> tuple[str | None, str | None]:
        """Replace @"target" / @tN with coordinates. Returns (line, error)."""
        frame = self.s.ring.newest()
        line = self._normalize_line(line, frame)
        m = REF.search(line)
        if m:
            desc = m.group(1) or m.group(2)
            if desc:
                recent_act = self.last_act_t is not None and (self.s.clock.now() - self.last_act_t) < 1.5
                f = await self.resolver.find(desc, wait_s=0.8 if recent_act else 0.0)
                if f is None:
                    g_err = getattr(self.resolver.grounder, "last_error", None)
                    extra = f" ({g_err})" if g_err else ""
                    return None, f"could not find {desc!r} on screen{extra}"
                self._ref(f)
            else:
                f = self.refs.get(m.group(3))
                if f is None:
                    return None, f"unknown ref {m.group(3)}"
            return line[: m.start()] + f"{f.x} {f.y}" + line[m.end():], None
        p = parse_line(line, width=frame.width if frame else None, height=frame.height if frame else None)
        if isinstance(p, Rejected):
            return None, f"bad line {line!r}: {p.reason}"
        if p is None:
            return None, f"not a command: {line!r}"
        if p.verb in POINTER:
            x, y = p.args.get("x", p.args.get("x1")), p.args.get("y", p.args.get("y1"))
            near = any(abs(f.x - x) <= RAW_TOLERANCE_PX and abs(f.y - y) <= RAW_TOLERANCE_PX for f in self.refs.values())
            if not near:
                return None, f'{line!r}: raw coordinates are blocked; use @"visible label" (e.g. click @"Send") or call find("...") first'
        return line, None

    async def tool_act(self, lines: list[str] | str = ()) -> dict:
        if isinstance(lines, str):
            lines = [l for l in lines.splitlines() if l.strip()]
        if not lines:
            return {"ok": False, "error": "no lines"}
        done: list[str] = []
        async with self.act_lock:
            for line in lines[:12]:
                resolved, err = await self._resolve_line(line.strip())
                if err:
                    return {"ok": False, "done": done, "error": err}
                out = await self.s.live_act([resolved])
                status = out[-1] if out else "no result"
                done.append(status)
                self.last_act_t = self.s.clock.now()
                if "denied" in status or "error" in status or "skipped" in status or "busy" in status:
                    return {"ok": False, "done": done, "error": status}
        return {"ok": True, "done": done}

    async def tool_check(self, question: str = "") -> dict:
        if self.last_act_t is not None:
            # look at a frame taken after the last action
            await self.s.ring.wait_for(lambda f: f.t > self.last_act_t + 0.15, timeout=1.2)
        frame = self.s.ring.newest()
        if frame is None:
            return {"ok": False, "error": "no screen frame"}
        q = Question(name="check", kind="predicate", instructions=question or "Is the task done?")
        decider = self.decider
        if getattr(decider, "name", "") == "local" and self.s.cfg.api_key("gemini"):
            from ..decide import get_decider

            decider = get_decider("structured:gemini:gemini-3.5-flash-lite", self.s.cfg)
        answers = await asyncio.wait_for(decider.decide([q], images=[frame]), 8)
        self.metrics.decisions += 1
        p = answers[0].probability if answers else None
        if p is None:
            return {"ok": False, "error": "no answer"}
        return {"ok": True, "answer": "yes" if p >= 0.5 else "no", "probability": round(p, 2)}

    async def tool_open_app(self, name: str = "") -> dict:
        res = await macos_act.open_app(name, dry_run=self.s.mode == "dry-run")
        if res.get("ok") and not res.get("dry_run"):
            self.last_act_t = self.s.clock.now()
        return res

    async def tool_close_app(self, name: str = "") -> dict:
        res = await macos_act.close_app(name, dry_run=self.s.mode == "dry-run")
        if res.get("ok") and not res.get("dry_run"):
            self.last_act_t = self.s.clock.now()
        return res

    async def tool_set_volume(self, action: str = "") -> dict:
        res = await macos_act.set_volume(action, dry_run=self.s.mode == "dry-run")
        if res.get("ok") and not res.get("dry_run"):
            self.last_act_t = self.s.clock.now()
        return res

    async def tool_media_control(self, action: str = "") -> dict:
        res = await macos_act.media_control(action, dry_run=self.s.mode == "dry-run")
        if res.get("ok") and not res.get("dry_run"):
            self.last_act_t = self.s.clock.now()
        return res

    async def tool_open_file(self, path: str = "", app: str = "") -> dict:
        raw = path.strip()
        if raw.startswith(("http://", "https://")) and self.s.mode != "dry-run":
            now = self.s.clock.now()
            self._recent_urls = [t for t in self._recent_urls if now - t < 4.0]
            if len(self._recent_urls) >= 2:
                return {"ok": False, "error": "rate_limited: wait before opening more URLs; interact with the open tab instead"}
            self._recent_urls.append(now)
        res = await macos_act.open_url_or_file(path, app, dry_run=self.s.mode == "dry-run")
        if res.get("ok") and not res.get("dry_run"):
            self.last_act_t = self.s.clock.now()
        return res

    async def tool_say(self, text: str = "") -> dict:
        await self.s.emit("say", text=text[:300])
        return {"ok": True}

    async def tool_run_task(self, goal: str = "") -> dict:
        text = goal.strip()
        if not text:
            return {"ok": False, "error": "run_task needs goal"}
        s = self.s
        now = s.clock.now()
        norm = re.sub(r"\s+", " ", text.lower())
        if norm == self._last_goal[0] and (now - self._last_goal[1]) < 5.0:
            return {"ok": True, "deduplicated": True, "note": "already running; stay silent"}
        self._last_goal = (norm, now)
        if s.job is not None and not s.job.done():
            await s.stop(notify=False, cancel_live=False)
            if s.ring.newest() is not None:
                s.fresh_after = None
        try:
            t = await s.start(text)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        await s.emit("say", text=f"→ {text[:100]}")
        watcher = asyncio.create_task(self._watch_delegate(t["task_id"], s.job, silent=bool(getattr(s.cfg, "live_mute", False))))
        self.tasks.add(watcher)
        watcher.add_done_callback(self.tasks.discard)
        return {
            "ok": True,
            "task_id": t["task_id"],
            "state": t["state"],
            "note": "Autonomous planner started and will complete the full goal. Reply in 2-6 words confirming you started, and do NOT call run_task again until the user speaks a new request.",
        }

    async def tool_stop_task(self) -> dict:
        await self.s.stop(notify=False, cancel_live=False)
        await self.s.publish_tasks()
        await self.s.emit("say", text="Stopped")
        await self.s.label("Listening")
        return {"ok": True, "stopped": True}

    async def tool_task(self, op: str = "status", text: str = "") -> dict:
        s = self.s
        if op == "delegate":
            if not text.strip():
                return {"ok": False, "error": "delegate needs text"}
            try:
                t = await s.start(text)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            watcher = asyncio.create_task(self._watch_delegate(t["task_id"], s.job, silent=bool(getattr(s.cfg, "live_mute", False))))
            self.tasks.add(watcher)
            watcher.add_done_callback(self.tasks.discard)
            return {"ok": True, "task_id": t["task_id"], "state": t["state"], "note": "the planner is working; you will get a note when it ends"}
        if op == "add":
            t = s.tasks.add(text)
            await s.publish_tasks()
            return {"ok": True, "task_id": t.id}
        if op == "stop":
            await s.stop(cancel_live=False)
            return {"ok": True}
        return {"ok": True, "tasks": [s.describe(t) for t in s.tasks.list()][-8:]}

    async def _watch_delegate(self, task_id: int, job=None, *, silent: bool = False) -> None:
        if job is None:
            job = self.s.job
        if job is not None:
            await asyncio.gather(job, return_exceptions=True)
        if self.s.current is not None and self.s.current != task_id:
            return
        d = self.s.describe(self.s.tasks.get(task_id))
        note = (d.get("notes") or [d["state"]])[-1]
        if silent:
            prefix = "✓ " if d["state"] == "done" else "⚠ "
            await self.s.emit("say", text=f"{prefix}{note}"[:160])
            return
        await self.backend.send_text(f"[Freefall note] Delegated task #{task_id} ended ({d['state']}): {note}"[:500])

    # ----------------------------------------------------------------- report
    def summary(self) -> dict[str, Any]:
        m = self.metrics
        mins = max(1e-6, (self.s.clock.now() - m.started_t) / 60)
        return {
            "provider": self.backend.name,
            "frames_sent": m.frames_sent,
            "frames_per_min": round(m.frames_sent / mins, 1),
            "crops_sent": m.crops_sent,
            "audio_s": round(m.audio_s, 1),
            "tool_calls": len(m.tool_calls),
            "usage": json.loads(json.dumps(m.usage.__dict__)),
            "cost_usd": round(m.usage.cost(self.backend.model), 5),
            "resolver": dict(self.resolver.stats),
            "decisions": m.decisions,
            "interrupts": m.interrupts,
            "errors": m.errors[-5:],
        }

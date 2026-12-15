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

from ..commands import POINTER, Command, Rejected, parse_line
from ..decide.base import Question
from ..types import Frame, ToolSpec
from .base import LiveBackend, LiveEvent, Usage
from .resolve import Found, Resolver

LIVE_PROMPT = """You are Freefall, a fast, direct voice-and-screen operator on the user's Mac. You hear the user live and see their screen continuously.

Rules (strict):
1. ACT FIRST, ONE TOOL AT A TIME: Call ONE tool immediately as soon as the user's intent is clear, then wait for its result before speaking or calling another tool. Never call the same tool twice in a row.
2. NEVER LIE ABOUT RESULTS: Only confirm an action succeeded after the tool returns ok=true. If a tool fails, state the exact reason in <= 6 words.
3. ULTRA-SHORT SINGLE REPLY: Speak ONCE per user request in 2–6 crisp words (e.g. "Opened VS Code.", "Closed WhatsApp.", "Done."). Never repeat yourself, no filler, never read coordinates aloud.
4. USE THE RIGHT TOOL:
   - To launch or focus any macOS app, ALWAYS call open_app(name).
   - To quit/close any macOS app, ALWAYS call close_app(name) (never try cmd+q or clicking the top menu bar).
   - To open a specific file, folder, or website URL (e.g. "open tetris.html", "open Downloads", "open https://x.com", "open pddtest_questions.json in VS Code"), ALWAYS call open_file(path, app) first — it searches ~/Downloads, ~/Desktop, ~/Documents and opens http/https URLs directly.
   - For UI interaction inside a visible window, call act(lines) using @"target" descriptions (or find refs @t1). NEVER write raw pixel coordinates (they are rejected).
   - macOS tips: in Finder, press cmd+o or double @"filename" to open a file (NEVER press enter in Finder — Enter renames!). Always use "~/" (e.g. "~/Downloads") instead of guessing "/Users/...". Add "wait 250" between clicking a menu and clicking a menu item. For browser games, check visible controls (usually left/right/down/up/space).
   - To scroll: use `scroll @"target" 0 300` (down) or `scroll @"target" 0 -300` (up), or `scroll down` / `scroll up`.
   - To fill a field: click @"the field", type "text", press enter.

Tools:
- open_app(name): launch or focus a macOS app by name (e.g. "Visual Studio Code", "Safari", "Google Chrome", "Terminal", "Finder").
- close_app(name): gracefully quit a running macOS app by name (e.g. "Visual Studio Code", "WhatsApp", "Safari").
- open_file(path, app): open a file, folder, or https:// URL (auto-searches ~/Downloads, ~/Desktop, ~/Documents); optionally specify app (e.g. "Visual Studio Code").
- act(lines): run Freefall command lines in order, one per item:
    click @"target"    double @"target"    move @"target"    scroll @"target" 0 300
    type "text"        press enter         press cmd+a       wait 300
- find(target): locate a visible UI element and return a ref like t1.
- check(question): yes/no check about the current screen.
- say(text): show a short message on screen (only when the user must read it).
- task(op, text): op "delegate" hands long multi-step jobs to the planner, "add" notes a task, "status" lists tasks, "stop" cancels the delegated job.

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
        "Open a file or folder by path or filename (auto-searches ~/Downloads, ~/Desktop, ~/Documents). Optional app name (e.g. 'Visual Studio Code').",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File/folder path (supports ~/) or filename to search for."},
                "app": {"type": "string", "description": "Optional macOS application name to open the file with."},
            },
            "required": ["path"],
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

    def _log(self, kind: str, **fields: Any) -> None:
        tel = getattr(self.s, "telemetry", None)
        if tel is not None:
            tel.event(kind, **fields)

    # ---------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        await self.backend.connect(LIVE_PROMPT, TOOLS)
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
            # Pause frame pushes while a tool is actively executing so Gemini
            # doesn't fire duplicate overlapping tool calls mid-action.
            while self.tasks and not self.closed:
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
            self.user_text = (self.user_text + ev.text) if not ev.final else ev.text
            self.trace.append({"t": round(s.clock.now(), 3), "user": self.user_text[-200:]})
            if ev.final and self.user_text.strip():
                self._log("live_user", text=self.user_text[-400:])
            await s.emit("live.transcript", role="user", text=self.user_text[-400:], final=ev.final)
        elif ev.kind == "transcript_out":
            self.agent_text += ev.text
            await s.emit("live.transcript", role="agent", text=self.agent_text[-400:], final=False)
        elif ev.kind == "audio_out":
            await s.emit_media(3, ev.audio)
        elif ev.kind == "activity":
            self.metrics.speech_events.append((s.clock.now(), ev.active))
            self.trace.append({"t": round(s.clock.now(), 3), "vad": "start" if ev.active else "end"})
            if ev.active:
                self.user_text = ""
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
                await s.emit("live.transcript", role="agent", text=self.agent_text[-400:], final=True)
            self.agent_text = ""
        elif ev.kind == "usage" and ev.usage:
            self.metrics.usage.add(ev.usage)
        elif ev.kind == "error":
            self.metrics.errors.append(ev.text[:200])
            self._log("live_error", error=ev.text[:300])

    # ------------------------------------------------------------------- tools
    async def _tool(self, ev: LiveEvent) -> None:
        t0 = self.s.clock.now()
        self.last_tool_t = t0
        sig = (ev.name, json.dumps(ev.args, sort_keys=True, default=str))
        if sig == self._last_tool_sig and (
            (t0 - self._last_tool_at) < 3.5 or (t0 - self._last_tool_done_at) < 3.5
        ):
            await self._reply(ev, {"ok": True, "deduplicated": True, "note": "already executed; do not repeat your reply"})
            return
        self._last_tool_sig = sig
        self._last_tool_at = t0
        handler = {
            "open_app": self.tool_open_app,
            "close_app": self.tool_close_app,
            "open_file": self.tool_open_file,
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
        app = name.strip()
        if not app or app.startswith("-") or "/" in app or "\x00" in app or len(app) > 80:
            return {"ok": False, "error": "invalid app name"}
        if self.s.mode == "dry-run":
            return {"ok": True, "dry_run": True, "note": f"would open {app}"}
        aliases = {
            "vs code": "Visual Studio Code",
            "vscode": "Visual Studio Code",
            "chrome": "Google Chrome",
        }
        candidates = [aliases.get(app.lower(), app)]
        if candidates[0] != app:
            candidates.append(app)
        last_err = ""
        for cand in candidates:
            proc = await asyncio.create_subprocess_exec(
                "open", "-a", cand,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            if proc.returncode == 0:
                self.last_act_t = self.s.clock.now()
                return {"ok": True, "opened": cand}
            last_err = stderr.decode("utf-8", errors="replace").strip()[:200]
        return {"ok": False, "error": last_err or f"could not open {app}"}

    async def tool_close_app(self, name: str = "") -> dict:
        app = name.strip()
        if not app or app.startswith("-") or "/" in app or "\x00" in app or len(app) > 80:
            return {"ok": False, "error": "invalid app name"}
        if self.s.mode == "dry-run":
            return {"ok": True, "dry_run": True, "note": f"would quit {app}"}
        aliases = {
            "vs code": "Visual Studio Code",
            "vscode": "Visual Studio Code",
            "chrome": "Google Chrome",
        }
        candidates = [aliases.get(app.lower(), app)]
        if candidates[0] != app:
            candidates.append(app)
        script = "on run argv\ntell application (item 1 of argv) to quit\nend run"
        last_err = ""
        for cand in candidates:
            proc = await asyncio.create_subprocess_exec(
                "osascript", "-e", script, cand,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            if proc.returncode == 0:
                self.last_act_t = self.s.clock.now()
                return {"ok": True, "closed": cand}
            last_err = stderr.decode("utf-8", errors="replace").strip()[:200]
        return {"ok": False, "error": last_err or f"could not close {app}"}

    async def tool_open_file(self, path: str = "", app: str = "") -> dict:
        from pathlib import Path

        raw = path.strip()
        if not raw or "\x00" in raw or len(raw) > 300:
            return {"ok": False, "error": "invalid path"}
        if self.s.mode == "dry-run":
            return {"ok": True, "dry_run": True, "note": f"would open {raw}"}

        # 0. Support web URLs directly (e.g. "https://x.com")
        if raw.startswith(("http://", "https://")):
            cmd = ["open"]
            app_name = app.strip()
            if app_name and not app_name.startswith("-") and "/" not in app_name and "\x00" not in app_name:
                aliases = {"chrome": "Google Chrome", "brave": "Brave Browser"}
                cmd += ["-a", aliases.get(app_name.lower(), app_name)]
            cmd.append(raw)
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            if proc.returncode == 0:
                self.last_act_t = self.s.clock.now()
                return {"ok": True, "opened": raw, "app": app_name or "default"}
            return {"ok": False, "error": stderr.decode("utf-8", errors="replace").strip()[:200] or "open failed"}

        # 1. Direct path check (supports ~/)
        target: Path | None = None
        direct = Path(raw).expanduser()
        if direct.exists():
            target = direct
        else:
            # 2. Search common user folders by exact, case-insensitive, or token match
            home = Path.home()
            norm = re.sub(r"[^a-z0-9]+", "", raw.lower())
            roots = [home / "Downloads", home / "Desktop", home / "Documents", home]
            best: tuple[int, Path] | None = None
            for root in roots:
                if not root.is_dir():
                    continue
                try:
                    entries = list(root.iterdir())
                except OSError:
                    continue
                for entry in entries:
                    name_low = entry.name.lower()
                    entry_norm = re.sub(r"[^a-z0-9]+", "", name_low)
                    if name_low == raw.lower():
                        best = (3, entry)
                        break
                    if norm and entry_norm == norm:
                        best = (2, entry) if best is None or 2 > best[0] else best
                    elif norm and norm in entry_norm:
                        best = (1, entry) if best is None or 1 > best[0] else best
                if best and best[0] == 3:
                    break
            if best:
                target = best[1]

        if target is None:
            return {"ok": False, "error": f"file not found: {raw}"}

        cmd = ["open"]
        app_name = app.strip()
        if app_name:
            if app_name.startswith("-") or "/" in app_name or "\x00" in app_name:
                return {"ok": False, "error": "invalid app name"}
            aliases = {"vs code": "Visual Studio Code", "vscode": "Visual Studio Code", "chrome": "Google Chrome"}
            cmd += ["-a", aliases.get(app_name.lower(), app_name)]
        cmd.append(str(target))

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        if proc.returncode == 0:
            self.last_act_t = self.s.clock.now()
            return {"ok": True, "opened": str(target), "app": app_name or "default"}
        return {"ok": False, "error": stderr.decode("utf-8", errors="replace").strip()[:200] or "open failed"}

    async def tool_say(self, text: str = "") -> dict:
        await self.s.emit("say", text=text[:300])
        return {"ok": True}

    async def tool_task(self, op: str = "status", text: str = "") -> dict:
        s = self.s
        if op == "delegate":
            if not text.strip():
                return {"ok": False, "error": "delegate needs text"}
            try:
                t = await s.start(text)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            watcher = asyncio.create_task(self._watch_delegate(t["task_id"]))
            self.tasks.add(watcher)
            watcher.add_done_callback(self.tasks.discard)
            return {"ok": True, "task_id": t["task_id"], "state": t["state"], "note": "the planner is working; you will get a note when it ends"}
        if op == "add":
            t = s.tasks.add(text)
            await s.publish_tasks()
            return {"ok": True, "task_id": t.id}
        if op == "stop":
            await s.stop()
            return {"ok": True}
        return {"ok": True, "tasks": [s.describe(t) for t in s.tasks.list()][-8:]}

    async def _watch_delegate(self, task_id: int) -> None:
        job = self.s.job
        if job is not None:
            await asyncio.gather(job, return_exceptions=True)
        d = self.s.describe(self.s.tasks.get(task_id))
        note = (d.get("notes") or [""])[-1]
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

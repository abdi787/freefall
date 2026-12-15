"""Live mode: offline tests (fake backend, local session, no network)."""
import array
import asyncio
import json
import math
from io import BytesIO

from PIL import Image

from freefall.config import Config
from freefall.live import make_backend, match_ax
from freefall.live.agent import voiced
from freefall.live.base import Usage, resample_pcm16
from freefall.live.fake import FakeLiveBackend
from freefall.live.gemini import GeminiLiveBackend, usage_from
from freefall.live.openai import OpenAIRealtimeBackend
from freefall.live.openai import usage_from as oa_usage
from freefall.server.session import Session
from freefall.types import Frame

FIXTURE = [
    dict(role="AXStaticText", value="Fixture", x=907, y=526, w=54, h=20),
    dict(role="AXTextField", placeholder="Search", id="search-field", x=907, y=558, w=259, h=20),
    dict(role="AXButton", label="Search", id="search-button", x=1172, y=558, w=57, h=20),
    dict(role="AXStaticText", id="result-label", value="Results for Jev", x=907, y=590, w=120, h=15),
    dict(role="AXButton", title="Jev result 1", id="result-1", x=907, y=612, w=90, h=16),
    dict(role="AXButton", title="Jev result 2", id="result-2", x=907, y=632, w=90, h=16),
    dict(role="AXButton", title="Jev result 3", id="result-3", x=907, y=652, w=90, h=16),
]


def tone(seconds, amp=0.3, rate=24000):
    a = array.array("h", (int(amp * 32767 * math.sin(2 * math.pi * 220 * i / rate)) for i in range(int(seconds * rate))))
    return a.tobytes()


def silence(seconds, rate=24000):
    return b"\0" * (int(seconds * rate) * 2)


def jpeg(w=1280, h=831):
    b = BytesIO()
    Image.new("RGB", (w, h), "black").save(b, "JPEG")
    return b.getvalue()


def test_match_ax_targets_and_ordinals():
    get = lambda t: (match_ax(t, FIXTURE) or ({},))[0].get("id")  # noqa: E731
    assert get("search field") == "search-field"
    assert get("the Search button") == "search-button"
    assert get("second result") == "result-2"
    assert get("the second result in the list") == "result-2"
    assert get("last result") == "result-3"
    assert get("send button") is None


def test_voiced_and_resample():
    assert voiced(tone(0.04)) and not voiced(silence(0.04))
    out = resample_pcm16(tone(0.1), 24000, 16000)
    assert abs(len(out) // 2 - 1600) <= 1


def test_usage_cost():
    u = usage_from({"promptTokensDetails": [{"modality": "AUDIO", "tokenCount": 1000}, {"modality": "IMAGE", "tokenCount": 2000},
                                            {"modality": "TEXT", "tokenCount": 500}], "responseTokenCount": 30, "thoughtsTokenCount": 20})
    assert (u.in_audio, u.in_image, u.in_text, u.out_text) == (1000, 2000, 500, 50)
    assert abs(u.cost("gemini-4-live") - (1000 * 3 + 2000 * 1 + 500 * 0.75 + 50 * 4.5) / 1e6) < 1e-12
    o = oa_usage({"input_token_details": {"audio_tokens": 10, "image_tokens": 5}, "output_token_details": {"text_tokens": 3}})
    assert (o.in_audio, o.in_image, o.out_text) == (10, 5, 3)
    assert Usage().cost("unknown-model") == 0.0


class StubGeminiSession:
    def __init__(self, msgs):
        self.msgs = list(msgs)

    async def recv_message(self):
        if not self.msgs:
            from freefall.providers.base import ProviderError

            raise ProviderError("closed")
        return self.msgs.pop(0)


def test_gemini_events_parsing():
    b = GeminiLiveBackend(api_key="k")
    b.session = StubGeminiSession([
        {"voiceActivity": {"type": "ACTIVITY_START"}},
        {"serverContent": {"inputTranscription": {"text": "search for Jev"}}},
        {"toolCall": {"functionCalls": [{"id": "c1", "name": "act", "args": {"lines": ["press enter"]}}]}},
        {"serverContent": {"interrupted": True}},
        {"serverContent": {"modelTurn": {"parts": [{"text": "internal thought without flag"}]},
                           "outputTranscription": {"text": "Done."}, "turnComplete": True},
         "usageMetadata": {"promptTokenCount": 10, "responseTokenCount": 2}},
    ])

    async def run():
        return [e async for e in b.events()]

    kinds = [(e.kind, e.name or e.text) for e in asyncio.run(run())]
    assert ("activity", "") in kinds
    assert ("transcript_in", "search for Jev") in kinds
    assert ("tool_call", "act") in kinds
    assert ("interrupted", "") in kinds
    assert ("transcript_out", "Done.") in kinds and ("turn_complete", "") in kinds
    assert ("transcript_out", "internal thought without flag") not in kinds
    assert kinds[-1][0] == "closed"


def test_openai_session_update_has_tools_and_vad():
    b = OpenAIRealtimeBackend(api_key="k")
    from freefall.live import TOOLS

    s = b.session_update("sys", TOOLS)["session"]
    assert {t["name"] for t in s["tools"]} == {"open_app", "close_app", "open_file", "set_volume", "media_control", "act", "find", "check", "say", "task"}
    assert s["audio"]["input"]["turn_detection"]["interrupt_response"] is True
    assert b.prefers_crops and b.max_fps <= 1


def local_session():
    cfg = Config(provider="fake:scripted", decider="local", grounder="", live_provider="fake:fixture")
    s = Session(cfg)
    s.capabilities = {"ax.query"}
    s.ring.push(Frame(jpeg(), 1280, 831, s.clock.now()))
    seen = []

    async def ax_query():
        seen.append(1)
        return FIXTURE

    s.ax_query = ax_query
    return s, seen


def test_live_agent_end_to_end_with_fake_backend():
    async def run():
        s, seen = local_session()
        await s.live_start()
        assert isinstance(s.live.backend, FakeLiveBackend)
        # utterance 1, pause, utterance 2, pause: sent like a client mic
        for chunk in (tone(0.6), silence(0.5), tone(0.6), silence(0.5)):
            for i in range(0, len(chunk), 1920):
                s.media(bytes([2]) + b"\0" * 12 + chunk[i : i + 1920])
            await asyncio.sleep(0.05)
        for _ in range(100):
            if len(s.live.backend.results) >= 3:
                break
            await asyncio.sleep(0.05)
        results = s.live.backend.results
        trace = s.live.trace
        await s.live_stop()
        return results, trace, seen

    results, trace, seen = asyncio.run(run())
    acts = [r for n, r in results if n == "act"]
    assert len(acts) == 2 and all(a["ok"] for a in acts), results
    assert acts[0]["done"][0].startswith("click 1036 568")  # search field center
    assert acts[1]["done"][0].startswith("click 952 640")  # second result center
    assert seen and any(t.get("vad") == "end" for t in trace)


def test_act_rejects_raw_coordinates_and_unknown_refs():
    async def run():
        s, _ = local_session()
        await s.live_start()
        a = s.live
        raw = await a.tool_act(["click 100 100"])
        ref = await a.tool_act(["click @t9"])
        found = await a.tool_find("Search button")
        by_ref = await a.tool_act([f"click @{found['ref']}"])
        near = await a.tool_act(["click 1200 567"])  # within 16 px of a find result
        await s.live_stop()
        return raw, ref, found, by_ref, near

    raw, ref, found, by_ref, near = asyncio.run(run())
    assert not raw["ok"] and "raw coordinates" in raw["error"]
    assert not ref["ok"] and "unknown ref" in ref["error"]
    assert found["found"] and found["via"] == "ax"
    assert by_ref["ok"] and near["ok"]


def test_frame_pacing_fast_when_speaking_slow_when_idle():
    async def run():
        s, _ = local_session()
        await s.live_start()
        a = s.live
        idle = a.frame_gap()
        a.last_voice_t = s.clock.now()
        talking = a.frame_gap()
        await s.live_stop()
        return idle, talking

    idle, talking = asyncio.run(run())
    assert idle == 3.0 and talking == 1.0


def test_live_protocol_events_route_audio_and_stop():
    class WS:
        def __init__(self):
            self.sent = []

        async def send(self, m):
            self.sent.append(m)

    async def run():
        s, _ = local_session()
        s.ws, s.local = WS(), False
        await s.receive(json.dumps({"type": "live.start", "data": {}}))
        s.media(bytes([2]) + b"\0" * 12 + tone(0.04))
        await asyncio.sleep(0.05)
        heard = s.live.metrics.audio_s
        await s.receive(json.dumps({"type": "computer.input.nack", "data": {"scope": "escape", "cmd_ids": [], "released": []}}))
        types = [json.loads(m)["type"] for m in s.ws.sent if isinstance(m, str)]
        return heard, s.live, types, len(s.audio)

    heard, live, types, buffered = asyncio.run(run())
    assert heard > 0 and buffered == 0  # live audio is not buffered for push-to-talk
    assert live is None  # Esc twice ends the live session
    assert types.count("live.state") == 2


def test_scripted_models_need_dry_run_or_a_declared_target_app():
    async def run():
        s, _ = local_session()
        s.local = False
        s.modes = {"dry-run", "background", "drive"}
        s.mode = "background"
        out = {"dry": s.scripted_ok("dry-run"), "bg_no_target": s.scripted_ok("background")}
        await s.live_start()
        out["live_act_no_target"] = await s.live_act(["press enter"])
        s.target_app = "FixtureApp"
        out["bg_target"] = s.scripted_ok("background")
        s.consent = True
        out["drive_target"] = s.scripted_ok("drive")
        await s.live_stop()
        return out

    out = asyncio.run(run())
    assert out["dry"] and not out["bg_no_target"] and out["bg_target"] and not out["drive_target"]
    assert out["live_act_no_target"][0].startswith("denied")


def test_grounder_follows_the_provider_coordinate_space():
    from freefall.live.resolve import ProviderGrounder

    class Stub:
        def __init__(self, space, reply):
            self.coordinate_space, self.reply, self.prompt = space, reply, ""

        async def stream(self, msgs, images=None, max_tokens=0):
            self.prompt = msgs[-1].content
            yield self.reply

    def grounder(provider):
        g = ProviderGrounder.__new__(ProviderGrounder)
        g.provider, g.calls, g.input_tokens, g.output_tokens = provider, 0, 0, 0
        return g

    frame = Frame(jpeg(1000, 800), 1000, 800, 0.0)
    grid = Stub("norm1000", "click 500 500")
    assert asyncio.run(grounder(grid).locate("Search", frame)) == (500, 400)
    assert "0-1000 grid" in grid.prompt
    px = Stub("pixels", "click 500 500")
    assert asyncio.run(grounder(px).locate("Search", frame)) == (500, 500)
    assert "1000x800" in px.prompt


def test_make_backend_specs():
    cfg = Config()
    assert make_backend("fake:fixture", cfg).name == "fake:fixture"
    try:
        make_backend("nope:x", cfg)
    except ValueError as exc:
        assert "unknown live provider" in str(exc)
    else:
        raise AssertionError


def test_resolve_unicode_and_fast_grounder_fallback():
    from freefall.live.resolve import Resolver, match_ax

    cands = [
        {"role": "AXButton", "title": "Поиск", "x": 100, "y": 20, "w": 60, "h": 24},
        {"role": "AXButton", "title": "Закрыть", "x": 200, "y": 20, "w": 60, "h": 24},
    ]
    matched = match_ax("кнопка Поиск", cands)
    assert matched is not None and matched[0]["title"] == "Поиск"

    ax_calls = 0

    async def static_ax():
        nonlocal ax_calls
        ax_calls += 1
        return cands

    class StubGrounder:
        name = "stub"
        last_error = None

        async def locate(self, target, frame):
            return (320, 240)

    r = Resolver(static_ax, StubGrounder(), lambda: Frame(jpeg(640, 480), 640, 480, 0.0))
    found = asyncio.run(r.find("nonexistent button", wait_s=1.5))
    assert found is not None and (found.x, found.y) == (320, 240)
    # Must bail out immediately once static AX repeats instead of polling 6+ times
    assert ax_calls <= 2


def test_live_normalize_scroll_pressed_and_quotes():
    from freefall.decide.fake import FakeDecider
    from freefall.live.agent import LiveAgent
    from freefall.live.resolve import Resolver

    s, _ = local_session()
    a = LiveAgent(s, FakeLiveBackend([]), Resolver(None, None, lambda: None), FakeDecider())
    frame = Frame(jpeg(1280, 800), 1280, 800, 0.0)

    assert a._normalize_line("pressed enter", frame) == "press enter"
    assert a._normalize_line('double "tetris.html"', frame) == 'double @"tetris.html"'
    assert a._normalize_line("scroll @t1 down 0 10", frame) == "scroll @t1 0 400"
    assert a._normalize_line("scroll @t1 up 5", frame) == "scroll @t1 0 -200"
    assert a._normalize_line("scroll down", frame) == "scroll 640 400 0 300"
    assert a._normalize_line("scroll up 10", frame) == "scroll 640 400 0 -400"


def test_live_open_close_file_and_dedupe():
    from freefall.decide.fake import FakeDecider
    from freefall.live.agent import LiveAgent
    from freefall.live.base import LiveEvent
    from freefall.live.resolve import Resolver

    s, _ = local_session()
    s.mode = "dry-run"
    backend = FakeLiveBackend([])
    a = LiveAgent(s, backend, Resolver(None, None, lambda: None), FakeDecider())

    async def run():
        r1 = await a.tool_open_app("Visual Studio Code")
        r2 = await a.tool_close_app("WhatsApp")
        r3 = await a.tool_open_file("https://x.com")
        r4 = await a.tool_open_app("-bad-flag")
        assert r1["ok"] and r1["dry_run"]
        assert r2["ok"] and r2["dry_run"]
        assert r3["ok"] and r3["dry_run"]
        assert not r4["ok"]

        # Dedupe rapid identical calls
        ev1 = LiveEvent("tool_call", call_id="c1", name="open_app", args={"name": "Safari"})
        ev2 = LiveEvent("tool_call", call_id="c2", name="open_app", args={"name": "Safari"})
        await a._tool(ev1)
        await a._tool(ev2)

        # Interrupted clears accumulated agent_text
        a.agent_text = "partial reply"
        await a._on_event(LiveEvent("interrupted"))
        assert a.agent_text == ""

    asyncio.run(run())
    assert len(backend.results) == 2
    assert backend.results[1][1].get("deduplicated") is True


def test_match_ax_rejects_one_char_prefix_and_tab_bar_hijack():
    chrome_tab = {"role": "AXTab", "title": "Home / X", "x": 100, "y": 40, "w": 180, "h": 30}
    other = {"role": "AXButton", "title": "Window", "x": 400, "y": 700, "w": 80, "h": 24}
    # "H input" / "W input" must NOT prefix-match "Home / X" or "Window"
    assert match_ax("H input", [chrome_tab, other]) is None
    assert match_ax("W input", [chrome_tab, other]) is None
    # "Home" must NOT hijack browser tab "Home / X" when page content isn't in AX
    assert match_ax("Home", [chrome_tab]) is None
    # Asking explicitly for the tab or exact title still works
    assert match_ax("X tab", [chrome_tab]) is not None
    assert match_ax("Home / X", [chrome_tab]) is not None


def test_planner_os_commands_volume_allow_drag_and_live_mute():
    from freefall.commands import Command, parse_line
    from freefall.decide.fake import FakeDecider
    from freefall.live.agent import LiveAgent
    from freefall.live.base import LiveEvent
    from freefall.live.resolve import Resolver
    from freefall.safety.gate import SafetyGate

    c1 = parse_line('open_app "Figma"')
    c2 = parse_line('close_app "Spotify"')
    c3 = parse_line('open_url "https://www.figma.com"')
    c4 = parse_line('volume "down"')
    assert isinstance(c1, Command) and c1.verb == "open_app" and c1.args["text"] == "Figma"
    assert isinstance(c2, Command) and c2.verb == "close_app" and c2.args["text"] == "Spotify"
    assert isinstance(c3, Command) and c3.verb == "open_url" and c3.args["text"] == "https://www.figma.com"
    assert isinstance(c4, Command) and c4.verb == "volume" and c4.args["text"] == "down"

    # allow_drag lets drag run without confirm when configured
    drag = parse_line("drag 10 20 100 200")
    assert SafetyGate(allow_drag=False).rule_check(drag).action == "confirm"
    assert SafetyGate(allow_drag=True).rule_check(drag) is None

    # set_volume dry-run & live_mute suppresses audio_out
    s, _ = local_session()
    s.mode = "dry-run"
    s.cfg.live_mute = True
    emitted_media = []

    async def fake_emit_media(kind, payload):
        emitted_media.append((kind, payload))

    s.emit_media = fake_emit_media
    a = LiveAgent(s, FakeLiveBackend([]), Resolver(None, None, lambda: None), FakeDecider())

    async def run():
        v_ok = await a.tool_set_volume("down")
        v_num = await a.tool_set_volume("45")
        v_bad = await a.tool_set_volume("999")
        assert v_ok["ok"] and v_ok["dry_run"]
        assert v_num["ok"] and v_num["volume"] == "45"
        assert not v_bad["ok"]
        await a._on_event(LiveEvent("audio_out", audio=b"\x01\x02"))

    asyncio.run(run())
    assert emitted_media == []


def test_planner_recovers_when_open_app_fails(monkeypatch):
    from freefall.providers.fake import FakeProvider
    from freefall.server.session import Session

    s = Session(Config(provider="gemini:gemini-3.5-flash-lite", decider="local", max_turns=3))
    s.mode = "drive"
    s.modes = {"dry-run", "drive"}
    s.consent = True
    s.ring.push(Frame(jpeg(640, 400), 640, 400, 0.0), seq=1)

    async def fake_open_app(name, *, dry_run=False):
        return {"ok": False, "error": f"Unable to find application named '{name}'"}

    opened_urls = []

    async def fake_open_url(path, app="", *, dry_run=False):
        opened_urls.append(path)
        return {"ok": True, "opened": path}

    monkeypatch.setattr("freefall.act.macos.open_app", fake_open_app)
    monkeypatch.setattr("freefall.act.macos.open_url_or_file", fake_open_url)
    planner = FakeProvider(script=['open_app "Figma"\n', 'open_url "https://www.figma.com"\ndone "Opened Figma web"\n'])
    monkeypatch.setattr("freefall.server.session.get_provider", lambda *_: planner)

    b = s.brain(planning=True)
    res = asyncio.run(b.run("Draw a red circle in Figma"))
    assert res.status == "done"
    assert opened_urls == ["https://www.figma.com"]
    assert not b.killswitch.stopped


def test_live_planner_router_mode_and_python_wait(monkeypatch):
    from freefall.decide.fake import FakeDecider
    from freefall.live.agent import ROUTER_TOOLS, LiveAgent
    from freefall.live.base import LiveEvent
    from freefall.live.resolve import Resolver
    from freefall.providers.fake import FakeProvider
    from freefall.server.session import Session

    s = Session(Config(provider="gemini:gemini-3.5-flash-lite", decider="local", live_mute=True, live_planner_router=True))
    s.ring.push(Frame(jpeg(640, 400), 640, 400, 0.0), seq=1)
    emitted = []

    async def fake_emit(kind, **data):
        emitted.append((kind, data))

    s.emit = fake_emit
    planner = FakeProvider(script=['wait 10\ndone "Drew red circle"\n'])
    monkeypatch.setattr("freefall.server.session.get_provider", lambda *_: planner)

    backend = FakeLiveBackend([])
    a = LiveAgent(s, backend, Resolver(None, None, lambda: s.ring.newest()), FakeDecider())

    async def run():
        await a.start()
        assert set(backend.tools) == {t.name for t in ROUTER_TOOLS}
        # Muted router mode keeps TTS audio_out silent while still showing text replies in the HUD bubble
        media_sent = []
        async def fake_emit_media(kind, payload):
            media_sent.append((kind, payload))
        s.emit_media = fake_emit_media
        await a._on_event(LiveEvent("audio_out", audio=b"\x00\x01" * 16))
        assert not media_sent
        await a._on_event(LiveEvent("transcript_out", text="Sure, I can help!"))
        assert any(k == "live.transcript" and d.get("role") == "agent" and "Sure" in d.get("text", "") for k, d in emitted)
        res = await a.tool_run_task("Draw a red circle in Figma")
        assert res["ok"]
        # Bare 'OK' filler does not clobber `→ <goal>` while the background planner task is running
        a.agent_text = ""
        await a._on_event(LiveEvent("transcript_out", text="OK."))
        assert not any(k == "live.transcript" and d.get("role") == "agent" and d.get("text") == "OK." for k, d in emitted)
        # Deduplicate immediate repeat
        dup = await a.tool_run_task("Draw a red circle in Figma")
        assert dup.get("deduplicated") is True
        if s.job is not None:
            await s.job
        await asyncio.gather(*list(a.tasks), return_exceptions=True)
        await a.close()

    asyncio.run(run())
    says = [d["text"] for k, d in emitted if k == "say"]
    assert any("Draw a red circle in Figma" in t for t in says)
    assert any(t.startswith("✓ ") for t in says)


def test_router_blocks_repeat_loop_until_new_user_speech(monkeypatch):
    from freefall.decide.fake import FakeDecider
    from freefall.live.agent import LiveAgent
    from freefall.live.base import LiveEvent
    from freefall.live.resolve import Resolver
    from freefall.providers.fake import FakeProvider
    from freefall.server.session import Session

    s = Session(Config(provider="gemini:gemini-3.5-flash-lite", decider="local", live_mute=True, live_planner_router=True))
    s.ring.push(Frame(jpeg(640, 400), 640, 400, 0.0), seq=1)
    starts = []

    async def fake_start(text, **kw):
        starts.append(text)
        t = s.tasks.add(text, activate=True)
        return s.describe(t)

    s.start = fake_start
    backend = FakeLiveBackend([])
    a = LiveAgent(s, backend, Resolver(None, None, lambda: s.ring.newest()), FakeDecider())

    async def run():
        await a.start()
        # User speaks once -> 1st run_task executes, 2nd & 3rd rogue repeats are blocked
        await a._on_event(LiveEvent("transcript_in", text="Draw a red circle in Figma.", final=True))
        await a._tool(LiveEvent("tool_call", call_id="c1", name="run_task", args={"goal": "Draw a red circle in Figma"}))
        await a._tool(LiveEvent("tool_call", call_id="c2", name="run_task", args={"goal": "Draw a red circle in Figma"}))
        await a._tool(LiveEvent("tool_call", call_id="c3", name="open_app", args={"name": "Spotify"}))
        assert len(starts) == 1
        assert backend.results[1][1].get("already_handled") is True
        assert backend.results[2][1].get("already_handled") is True
        # New user speech unlocks the next tool call immediately
        await a._on_event(LiveEvent("transcript_in", text="Open Spotify.", final=True))
        await a._tool(LiveEvent("tool_call", call_id="c4", name="run_task", args={"goal": "Open Spotify"}))
        assert len(starts) == 2
        await a.close()

    asyncio.run(run())


def test_done_verifier_rejects_premature_done_and_continues(monkeypatch):
    from freefall.decide.base import Answer
    from freefall.providers.fake import FakeProvider
    from freefall.server.session import Session

    class SequenceVerifier:
        name = "fake-vision-verifier"
        def __init__(self, probs):
            self.probs = list(probs)
        async def decide(self, questions, *, text="", images=(), state=None):
            p = self.probs.pop(0) if self.probs else 1.0
            return [Answer(q.name, q.kind, probability=p, backend=self.name, latency_ms=5.0) for q in questions]

    s = Session(Config(provider="gemini:gemini-3.5-flash-lite", decider="local", max_turns=4))
    s.mode = "drive"
    s.modes = {"dry-run", "drive"}
    s.consent = True
    s.ring.push(Frame(jpeg(640, 400), 640, 400, 0.0), seq=1)
    planner = FakeProvider(script=['done "Premature gray circle"\n', 'done "Actually red circle"\n'])
    monkeypatch.setattr("freefall.server.session.get_provider", lambda *_: planner)

    b = s.brain(planning=True)
    b.done_verifier = SequenceVerifier([0.05, 0.95])
    res = asyncio.run(b.run("Draw a red circle in Figma"))
    assert res.status == "done"
    assert res.turns == 2
    assert res.summary == "Actually red circle"


def test_no_same_turn_done_defers_meta_and_nav_done(monkeypatch):
    from freefall.providers.fake import FakeProvider
    from freefall.server.session import Session

    s = Session(Config(provider="gemini:gemini-3.5-flash-lite", decider="local", max_turns=4, no_same_turn_done=True))
    s.mode = "drive"
    s.modes = {"dry-run", "drive"}
    s.consent = True
    s.ring.push(Frame(jpeg(640, 400), 640, 400, 0.0), seq=1)

    async def fake_open_url(path, app="", *, dry_run=False):
        return {"ok": True, "opened": path}

    monkeypatch.setattr("freefall.act.macos.open_url_or_file", fake_open_url)
    # Turn 1: meta-only + done (deferred), Turn 2: open_url + done (deferred), Turn 3: verified done
    planner = FakeProvider(
        script=[
            'task add "x"\ndone "fake"\n',
            'open_url "https://www.figma.com"\ndone "too early"\n',
            'done "Truly done"\n',
        ]
    )
    monkeypatch.setattr("freefall.server.session.get_provider", lambda *_: planner)

    b = s.brain(planning=True)
    res = asyncio.run(b.run("Draw a red circle in Figma"))
    assert res.status == "done"
    assert res.turns == 3
    assert res.summary == "Truly done"


def test_stale_disabled_for_animated_and_multishape_turns():
    from io import BytesIO
    from PIL import Image
    from freefall.commands import parse_line
    from freefall.server.dispatch import stale

    def solid(rgb):
        buf = BytesIO()
        Image.new("RGB", (100, 100), rgb).save(buf, "JPEG")
        return buf.getvalue()

    f1 = Frame(solid((10, 10, 10)), 100, 100, 1.0, seq=1)
    f2 = Frame(solid((240, 20, 20)), 100, 100, 5.0, seq=2)
    cmd = parse_line("click 50 50")
    assert stale(cmd, f1, f2, 5.0, max_age_s=1.5)
    assert not stale(cmd, f1, f2, 5.0, max_age_s=0.0)


def test_ax_map_crosshair_repeat_guard_and_media_control():
    from io import BytesIO
    from PIL import Image
    from freefall.act import macos as macos_act
    from freefall.brain.loop import format_ax_elements, mark_last_click
    from freefall.commands import Command, NORM1000, parse_line

    buf = BytesIO()
    Image.new("RGB", (1000, 1000), (255, 255, 255)).save(buf, "JPEG")
    f = Frame(buf.getvalue(), 1000, 1000, 0.0)

    els = [
        {"role": "AXMenuBarItem", "title": "File", "x": 20, "y": 5, "w": 30, "h": 20},
        {"role": "AXButton", "title": "Stickers", "x": 800, "y": 330, "w": 30, "h": 18},
        {"role": "AXStaticText", "title": "Nurasyl 110", "x": 300, "y": 290, "w": 80, "h": 20},
    ]
    summary = format_ax_elements(els, f, "Send a sticker to Nurasyl 110", NORM1000)
    assert summary is not None
    assert 'Btn "Stickers" 815 339' in summary
    assert 'Txt "Nurasyl 110" 340 300' in summary
    assert "File" not in summary  # menu bar excluded

    marked = mark_last_click(f, (500, 500))
    assert marked.jpeg != f.jpeg
    assert marked.width == f.width and marked.height == f.height

    # media command parsing & dry-run
    c = parse_line('media "pause"')
    assert isinstance(c, Command) and c.verb == "media" and c.args["text"] == "pause"
    r_ok = asyncio.run(macos_act.media_control("pause", dry_run=True))
    r_bad = asyncio.run(macos_act.media_control("teleport", dry_run=True))
    assert r_ok["ok"] and r_ok["dry_run"]
    assert not r_bad["ok"]

    # hold mouse X Y parsing, grid conversion, and allow_drag approval
    from freefall.commands import grid_to_frame
    from freefall.safety.gate import SafetyGate, Verdict

    hm = parse_line("hold mouse 800 500")
    rm = parse_line("release mouse 800 500 left")
    assert isinstance(hm, Command) and hm.args["x"] == 800 and hm.args["y"] == 500 and hm.args["button"] == "left"
    assert isinstance(rm, Command) and rm.verb == "release" and rm.args["key"] == "mouse"
    hm_px = grid_to_frame(hm, 1000, 800)
    assert hm_px.args["x"] == 800 and hm_px.args["y"] == 400
    assert SafetyGate(allow_drag=True).ordered_verdict(hm, Verdict("allow")).action == "allow"
    assert SafetyGate(allow_drag=False).ordered_verdict(hm, Verdict("allow")).action == "confirm"

"""Per-run bridge from the streaming planner to an acknowledging client."""

import asyncio
import uuid
from io import BytesIO

from PIL import Image, ImageChops, ImageStat
from ..act import macos as macos_act
from ..act.quartz import DryRunBackend
from ..act.executor import Executor, ExecResult
from ..brain.loop import Brain
from ..clock import ActionTiming
from ..commands import MUTATING, POINTER, Command, parse_line
from ..safety.gate import SafetyGate


def target(cmd, frame):
    if cmd.verb not in POINTER:
        return None
    a = cmd.args
    return dict(
        x=a.get("x", a.get("x1")),
        y=a.get("y", a.get("y1")),
        display=frame.meta.get("display", 0),
    )


def stale(cmd, frame, latest, now, *, max_age_s=1.5, min_diff=0.0):
    point = target(cmd, frame)
    if max_age_s <= 0 or not point or latest is frame or now - frame.t <= max_age_s:
        return False
    if (frame.width, frame.height, frame.meta.get("display")) != (
        latest.width,
        latest.height,
        latest.meta.get("display"),
    ):
        return True
    if frame.jpeg == latest.jpeg:
        return False
    x, y = point["x"], point["y"]
    u, v = cmd.args.get("x2", x), cmd.args.get("y2", y)
    box = (
        max(0, min(x, u) - 8),
        max(0, min(y, v) - 8),
        min(frame.width, max(x, u) + 9),
        min(frame.height, max(y, v) + 9),
    )

    with Image.open(BytesIO(frame.jpeg)) as im_a, Image.open(BytesIO(latest.jpeg)) as im_b:
        ca, cb = im_a.crop(box), im_b.crop(box)
        if min_diff <= 0:
            return ca.tobytes() != cb.tobytes()
        diff = ImageChops.difference(ca.convert("L"), cb.convert("L"))
        return ImageStat.Stat(diff).mean[0] >= min_diff


class WireGate(SafetyGate):
    def __init__(self, session, decider):
        self.s = session
        cfg = session.cfg
        super().__init__(
            decider,
            live=session.mode != "dry-run",
            confirm=self.ask,
            threshold=cfg.risk_threshold,
            timeout_s=cfg.risk_timeout_s,
            mode=cfg.risk_check,
            allow_drag=cfg.allow_drag,
        )

        self.held = session.held

    async def ask(self, cmd, verdict):
        s = self.s
        key = uuid.uuid4().hex
        await s.label("Waiting for you")
        approved = await s.request(
            key,
            "confirm.request",
            60,
            confirm_id=key,
            cmd_id=s.cmd_id,
            summary=cmd.raw + (" (held: " + ", ".join(sorted(self.held)) + ")" if self.held else ""),
            countdown_s=60,
        )
        await s.label("Working")
        return approved is True

    async def finalize(self, cmd, v):
        v = self.ordered_verdict(cmd, v)
        s = self.s
        await s.emit(
            "computer.safety.finished",
            cmd_id=s.cmd_id,
            outcome="block" if v.action == "deny" else v.action,
            risk=v.risk,
            reason=v.reason,
        )
        return await super().finalize(cmd, v)


class DryRunOnly(ValueError):
    """A scripted (fake:) planner asked to act outside dry-run."""

    MESSAGE = ("The Demo model is scripted and runs in dry-run only. "
               "Switch to Dry-run, or pick a real model for Background or Drive.")

    def __init__(self, message: str = MESSAGE):
        super().__init__(message)


SCRIPTED_VENDORS = {"fake"}


def scripted(spec: str | None) -> bool:
    """True for providers that replay a fixed script instead of looking at the screen."""
    return (spec or "").partition(":")[0].strip().lower() in SCRIPTED_VENDORS


class WireSink(Executor):
    def __init__(self, session, scripted=False):
        super().__init__(DryRunBackend(), session.clock)
        self.s = session
        # Set when a scripted planner drives this sink: its lines never leave dry-run.
        self.scripted = scripted

    async def execute(self, cmd, frame):
        s = self.s
        if self.scripted and not s.scripted_ok(s.mode):
            return ExecResult(cmd, error="dry_run_only")
        if cmd.verb == "say":
            await s.emit("say", text=cmd.args["text"])
        if cmd.verb in ("task", "note"):
            await s.publish_tasks()
        if cmd.verb in ("hold", "release") and cmd.args.get("key") == "mouse":
            # Swift client expects `move X Y` followed by `hold mouse [button]` (no X Y on hold/release).
            button = cmd.args.get("button", "left")
            if not s.local and cmd.verb == "hold" and "x" in cmd.args and "y" in cmd.args:
                orig_id = s.cmd_id
                s.serial += 1
                move_id = f"c_{s.serial:012d}"
                s.cmd_id = move_id
                move_item = dict(
                    cmd_id=move_id,
                    line=f"move {cmd.args['x']} {cmd.args['y']}",
                    seq=frame.seq,
                    frame_seq=(s.ring.newest().seq if s.ring.newest() is not None else frame.seq),
                    mode=s.mode,
                    target=dict(x=cmd.args["x"], y=cmd.args["y"], display=frame.meta.get("display", 0)),
                )
                await s.label("Working")
                try:
                    await s.request(move_id, "computer.commands", 30, cmds=[move_item])
                finally:
                    s.cmd_id = orig_id
            cmd = Command(cmd.verb, {"key": "mouse", "button": button, "modifier": False}, f"{cmd.verb} mouse {button}", cmd.index, source=cmd.source)
        if cmd.verb == "wait":
            if s.mode != "dry-run":
                await asyncio.sleep(cmd.args["ms"] / 1000.0)
            return ExecResult(cmd, posted_t=s.clock.now())
        if cmd.verb in ("open_app", "close_app", "open_url", "volume", "media"):
            s.validate_mode(s.mode)
            dry = s.mode == "dry-run"
            await s.label("Working")
            text = cmd.args["text"]
            if cmd.verb == "open_app":
                res = await macos_act.open_app(text, dry_run=dry)
            elif cmd.verb == "close_app":
                res = await macos_act.close_app(text, dry_run=dry)
            elif cmd.verb == "open_url":
                res = await macos_act.open_url_or_file(text, dry_run=dry)
            elif cmd.verb == "volume":
                res = await macos_act.set_volume(text, dry_run=dry)
            else:
                res = await macos_act.media_control(text, dry_run=dry)
            if not res.get("ok"):
                return ExecResult(cmd, error=str(res.get("error") or f"{cmd.verb} failed"))
            s.acted.append((s.clock.now(), cmd.verb, cmd.raw))
            return ExecResult(cmd, posted_t=s.clock.now())
        if s.local:
            return await super().execute(cmd, frame)
        s.validate_mode(s.mode)
        max_age = getattr(s.cfg, "stale_target_s", 1.5)
        latest = s.ring.newest()
        if max_age > 0 and stale(cmd, frame, latest, s.clock.now(), max_age_s=max_age):
            return ExecResult(cmd, error="stale_target")
        if cmd.verb == "inspect":
            await s.emit(
                "ink.draw", shape="rect", params=cmd.args, color="#4285ff", ttl_ms=1200
            )
        # When stale checks are disabled (`stale_target_s <= 0`), tag commands with the
        # newest frame_seq so the client's 1.5 s FrameHistory doesn't false-reject
        # multi-shape batches or animated game buttons.
        wire_frame_seq = (latest.seq if latest is not None else frame.seq) if max_age <= 0 else frame.seq
        item = dict(
            cmd_id=s.cmd_id,
            line=cmd.raw,
            seq=frame.seq,
            frame_seq=wire_frame_seq,
            mode=s.mode,
        )
        if point := target(cmd, frame):
            item["target"] = point
        await s.label("Working")
        reply = await s.request(s.cmd_id, "computer.commands", 30, cmds=[item])
        if not reply or reply.get("ok") is not True:
            return ExecResult(
                cmd, error=(reply or {}).get("error") or "no acknowledgement"
            )
        if cmd.verb in MUTATING:
            s.acted.append((s.clock.now(), cmd.verb, cmd.raw))
        return ExecResult(cmd, posted_t=s.clock.now())


class SessionBrain(Brain):
    async def _dispatch(self, cmd, timing, frame, assessment=None):
        if cmd.verb == "point":
            # Not sent to the client: the pointer lane returns lines, and each
            # one comes back through this method (cmd id, gate, client ack).
            return await Brain._dispatch(self, cmd, timing, frame, assessment)
        s = self.executor.s
        if self.interrupted.is_set() or self.killswitch.stopped:
            if assessment:
                assessment.cancel()
            return
        if not s.local:
            self.executor.held.keys = list(s.state.get("held", []))
        s.serial += 1
        s.cmd_id = f"c_{s.serial:012d}"
        await s.emit("computer.safety.started", cmd_id=s.cmd_id)
        await super()._dispatch(cmd, timing, frame, assessment)
        timing.extra["cmd_id"] = s.cmd_id
        await self.report(timing)
        error = timing.extra.get("error")
        if error or timing.extra.get("verdict") == "deny":
            self._done_summary = None
            recoverable = (
                error is not None
                and error != "dry_run_only"
                and timing.extra.get("verdict") != "deny"
                and cmd.verb in ("open_app", "close_app", "open_url", "volume", "media")
            )
            self.interrupt("recoverable_error" if recoverable else "command rejected")
            if error == "stale_target":
                if not await s.ring.wait_for(lambda f: f.seq > frame.seq, 5):
                    self.killswitch.trigger("no fresh frame")
            elif not recoverable:
                self.killswitch.trigger("command failed or denied")

    async def report(self, timing):
        c = timing.clocks()
        await self.executor.s.emit(
            "clock.report",
            cmd_id=timing.extra["cmd_id"],
            obs=c["observation"],
            net=c["transport"],
            inf=c["inference"],
            line=c["line"],
            disp=c["dispatch"],
            app=c["app_response"],
            fb=c["feedback"],
        )

    async def report_updates(self):
        """Re-send clocks that gained app response or feedback since."""
        for t in self.timings:
            if t.app_response_t is not None and t.extra.get("reported") != (
                t.app_response_t,
                t.feedback_t,
            ):
                await self.report(t)
                t.extra["reported"] = (t.app_response_t, t.feedback_t)

    async def _turn(self, turn):
        result = await super()._turn(turn)
        await self.report_updates()
        return result

    async def run(self, task):
        result = await super().run(task)
        await self.report_updates()
        return result

    async def raw(self, lines):
        frame = self.ring.newest()
        if not frame or not lines:
            raise ValueError("need a frame and at least one command")
        commands = [
            parse_line(line, width=frame.width, height=frame.height) for line in lines
        ]
        if any(
            not isinstance(c, Command) or "\n" in line or "\r" in line
            for c, line in zip(commands, lines)
        ):
            raise ValueError("invalid command batch")
        self.task = "Direct commands"
        for i, cmd in enumerate(commands, 1):
            t = self.clock.now()
            await self._dispatch(
                cmd, ActionTiming(1, i, cmd.raw, frame.t, t, t, t, t), frame
            )
            if self.interrupted.is_set() or self.timings[-1].extra["verdict"] == "deny":
                break
        return self.confirmed

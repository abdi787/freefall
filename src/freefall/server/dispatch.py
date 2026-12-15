"""Per-run bridge from the streaming planner to an acknowledging client."""

import asyncio
import uuid
from io import BytesIO

from PIL import Image
from ..act import macos as macos_act
from ..act.quartz import DryRunBackend
from ..act.executor import Executor, ExecResult
from ..brain.loop import Brain
from ..clock import ActionTiming
from ..commands import COORD_VERBS, ELEMENT_REF_VERBS, GUIDE_VERBS, MUTATING, Command, describe_command, parse_line
from ..safety.gate import SafetyGate

OS_VERBS = {"open_app", "close_app", "open_url", "volume", "media"}


def target(cmd, frame):
    if cmd.verb in ELEMENT_REF_VERBS:
        el = cmd.args["element"]
        return dict(x=el["x"] + el["w"] // 2, y=el["y"] + el["h"] // 2, display=frame.meta.get("display", 0))
    if cmd.verb not in COORD_VERBS:
        return None
    a = cmd.args
    return dict(
        x=a.get("x", a.get("x1")),
        y=a.get("y", a.get("y1")),
        display=frame.meta.get("display", 0),
    )


def stale(cmd, frame, latest, now, stale_s=1.5):
    if stale_s <= 0 or cmd.verb in ELEMENT_REF_VERBS:
        return False  # disabled or client re-reads the element itself before acting
    point = target(cmd, frame)
    if not point or latest is frame or now - frame.t <= stale_s:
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
    box = (min(x, u) - 8, min(y, v) - 8, max(x, u) + 9, max(y, v) + 9)

    def pixels(f):
        with Image.open(BytesIO(f.jpeg)) as im:
            return im.crop(box).tobytes()

    return pixels(frame) != pixels(latest)


class WireGate(SafetyGate):
    def __init__(self, session, decider):
        self.s = session
        cfg = session.cfg
        live = session.mode != "dry-run"
        super().__init__(
            decider,
            live=live,
            confirm=self.ask,
            threshold=cfg.risk_threshold,
            timeout_s=cfg.risk_timeout_s,
            # risk_check = "off" only applies to dry runs. In background and
            # drive mode, sends, deletes, purchases, payments and credentials
            # are always risk-checked, whatever the config file says; they ask
            # first unless the user turned confirmations off in the app.
            mode=cfg.risk_check if not live else "mutating",
            confirmations=getattr(session, "confirmations", True),
            allow_drag=getattr(cfg, "allow_drag", False),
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
            summary=describe_command(cmd) + (" (held: " + ", ".join(sorted(self.held)) + ")" if self.held else ""),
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
        if s.mode == "guide" and cmd.verb not in GUIDE_VERBS:
            # The brain refuses these first; this holds even if a caller skips it.
            return ExecResult(cmd, error="guide_mode: Guide never acts")
        if cmd.verb == "say":
            await s.emit("say", text=cmd.args["text"])
        if cmd.verb in ("task", "note"):
            await s.publish_tasks()
        if cmd.verb in OS_VERBS:
            dry = s.mode == "dry-run"
            txt = cmd.args["text"]
            if cmd.verb == "open_app":
                res = await macos_act.open_app(txt, dry_run=dry)
            elif cmd.verb == "close_app":
                res = await macos_act.close_app(txt, dry_run=dry)
            elif cmd.verb == "open_url":
                res = await macos_act.open_url_or_file(txt, dry_run=dry)
            elif cmd.verb == "volume":
                res = await macos_act.set_volume(txt, dry_run=dry)
            else:
                res = await macos_act.media_control(txt, dry_run=dry)
            if not res.get("ok"):
                return ExecResult(cmd, error=str(res.get("error") or f"{cmd.verb} failed"))
            s.acted.append((s.clock.now(), cmd.verb, cmd.raw))
            return ExecResult(cmd, posted_t=s.clock.now())
        if cmd.verb == "wait":
            # Sleep on the Python side so Freefall.app never holds busy=true
            # during a wait (preventing false trackpad Paused aborts).
            ms = int(cmd.args.get("ms", 0))
            if ms > 0 and s.mode != "dry-run":
                await asyncio.sleep(ms / 1000.0)
            return ExecResult(cmd, posted_t=s.clock.now())
        if s.local:
            res = await super().execute(cmd, frame)
            if cmd.verb == "scroll" and res.error is None:
                s.last_scroll = (s.clock.now(), cmd.args["dx"], cmd.args["dy"])
            return res
        s.validate_mode(s.mode)
        stale_s = float(getattr(s.cfg, "stale_target_s", 1.5))
        latest = s.ring.newest()
        if stale(cmd, frame, latest, s.clock.now(), stale_s=stale_s):
            return ExecResult(cmd, error="stale_target")
        if cmd.verb == "inspect":
            await s.emit(
                "ink.draw", shape="rect", params=cmd.args, color="#4285ff", ttl_ms=1200
            )
        # Stamp latest frame_seq when stale_target_s <= 0 so the Swift client's
        # FrameHistory does not drop animated buttons or multi-shape batches.
        send_seq = latest.seq if (stale_s <= 0 and latest is not None) else frame.seq
        wire_line = cmd.raw
        if cmd.verb in {"hold", "release"} and cmd.args.get("key") == "mouse" and "x" in cmd.args:
            move_id = s.cmd_id + "_mv"
            move_item = dict(
                cmd_id=move_id,
                line=f"move {cmd.args['x']} {cmd.args['y']}",
                seq=send_seq,
                frame_seq=send_seq,
                mode=s.mode,
                target=dict(x=cmd.args["x"], y=cmd.args["y"], display=frame.meta.get("display", 0)),
            )
            await s.label("Working")
            mrep = await s.request(move_id, "computer.commands", 30, cmds=[move_item])
            if not mrep or mrep.get("ok") is not True:
                return ExecResult(cmd, error=(mrep or {}).get("error") or "no acknowledgement")
            btn = cmd.args.get("button", "left")
            wire_line = f"{cmd.verb} mouse" + (f" {btn}" if btn != "left" else "")
        item = dict(
            cmd_id=s.cmd_id,
            line=wire_line,
            seq=send_seq,
            frame_seq=send_seq,
            mode=s.mode,
        )
        if point := target(cmd, frame):
            item["target"] = point
        if cmd.verb in ELEMENT_REF_VERBS:
            if cmd.args.get("table") is None:
                return ExecResult(cmd, error="no element table")
            # The client resolves #N in this table and re-reads the element.
            item["element"] = dict(table=cmd.args["table"], n=cmd.args["el"])
        await s.label("Working")
        reply = await s.request(s.cmd_id, "computer.commands", 30, cmds=[item])
        if not reply or reply.get("ok") is not True:
            return ExecResult(
                cmd, error=(reply or {}).get("error") or "no acknowledgement"
            )
        if cmd.verb in MUTATING:
            s.acted.append((s.clock.now(), cmd.verb, cmd.raw))
        if cmd.verb == "scroll":  # "again" / "a little more" repeat it (instant.py)
            s.last_scroll = (s.clock.now(), cmd.args["dx"], cmd.args["dy"])
        return ExecResult(cmd, posted_t=s.clock.now())


class SessionBrain(Brain):
    def frontmost_app(self):
        """The client's last report (client.state); None in Private mode when
        another app is in front, or before the first report."""
        name = self.executor.s.state.get("frontmost_app")
        return name if isinstance(name, str) else None

    async def _dispatch(self, cmd, timing, frame, assessment=None):
        if cmd.verb == "point" or self.refuses(cmd):
            # Not sent to the client: the pointer lane returns lines, and each
            # one comes back through this method (cmd id, gate, client ack).
            # Guide mode refuses acting lines before they get a command id.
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
            self.interrupt("command rejected")
            if error == "stale_target":
                if not await s.ring.wait_for(lambda f: f.seq > frame.seq, 5):
                    self.killswitch.trigger("no fresh frame")
            elif cmd.verb in OS_VERBS or error == "open_not_found":
                # Recoverable OS failure (e.g. desktop app not installed): let the
                # planner see the feedback and try a web fallback next turn.
                pass
            else:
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
        table = self.elements.for_frame(frame.width, frame.height) if self.elements else None
        commands = [
            parse_line(line, width=frame.width, height=frame.height, elements=table)
            for line in lines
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

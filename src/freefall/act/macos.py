"""Fast native macOS OS helpers shared by the planner and Live agent.

All subprocess calls use argv arrays (never a shell) and validate inputs strictly.
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

APP_ALIASES: dict[str, str] = {
    "vs code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "code": "Visual Studio Code",
    "chrome": "Google Chrome",
    "brave": "Brave Browser",
    "iterm": "iTerm",
}


def _valid_app_name(name: str) -> str | None:
    app = name.strip()
    if not app or app.startswith("-") or "/" in app or "\x00" in app or len(app) > 80:
        return None
    return app


def _app_candidates(app: str) -> list[str]:
    primary = APP_ALIASES.get(app.lower(), app)
    return [primary, app] if primary != app else [primary]


async def open_app(name: str, *, dry_run: bool = False) -> dict:
    """Launch, focus, and unminimize a macOS app by name."""
    app = _valid_app_name(name)
    if app is None:
        return {"ok": False, "error": "invalid app name"}
    if dry_run:
        return {"ok": True, "dry_run": True, "opened": app, "note": f"would open {app}"}
    last_err = ""
    for cand in _app_candidates(app):
        proc = await asyncio.create_subprocess_exec(
            "open", "-a", cand,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        if proc.returncode == 0:
            # Fire-and-forget unminimize / bring-to-front so open_app returns in ~60 ms
            # instead of blocking ~800 ms on AppleScript.
            script = (
                "on run argv\n"
                "try\n"
                "tell application (item 1 of argv)\n"
                "reopen\n"
                "activate\n"
                "end tell\n"
                "end try\n"
                "end run"
            )

            async def _reopen(target: str) -> None:
                try:
                    reopen = await asyncio.create_subprocess_exec(
                        "osascript", "-e", script, target,
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                    await asyncio.wait_for(reopen.communicate(), timeout=1.5)
                except Exception:
                    pass

            asyncio.create_task(_reopen(cand))
            return {"ok": True, "opened": cand}
        last_err = stderr.decode("utf-8", errors="replace").strip()[:200]
    return {"ok": False, "error": last_err or f"could not open {app}"}


async def close_app(name: str, *, dry_run: bool = False) -> dict:
    """Gracefully quit a running macOS app by name."""
    app = _valid_app_name(name)
    if app is None:
        return {"ok": False, "error": "invalid app name"}
    if dry_run:
        return {"ok": True, "dry_run": True, "closed": app, "note": f"would quit {app}"}
    script = "on run argv\ntell application (item 1 of argv) to quit\nend run"
    last_err = ""
    for cand in _app_candidates(app):
        proc = await asyncio.create_subprocess_exec(
            "osascript", "-e", script, cand,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        if proc.returncode == 0:
            return {"ok": True, "closed": cand}
        last_err = stderr.decode("utf-8", errors="replace").strip()[:200]
    return {"ok": False, "error": last_err or f"could not close {app}"}


async def open_url_or_file(path: str, app: str = "", *, dry_run: bool = False) -> dict:
    """Open an http(s) URL, a local path (with ~/), or search ~/Downloads, Desktop, Documents."""
    raw = path.strip()
    if not raw or "\x00" in raw or len(raw) > 300:
        return {"ok": False, "error": "invalid path"}
    if dry_run:
        return {"ok": True, "dry_run": True, "opened": raw, "note": f"would open {raw}"}

    app_name = app.strip()
    resolved_app = ""
    if app_name:
        valid = _valid_app_name(app_name)
        if valid is None:
            return {"ok": False, "error": "invalid app name"}
        resolved_app = APP_ALIASES.get(valid.lower(), valid)

    # 0. Web URLs directly
    if raw.startswith(("http://", "https://")):
        cmd = ["open"] + (["-a", resolved_app] if resolved_app else []) + [raw]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        if proc.returncode == 0:
            return {"ok": True, "opened": raw, "app": resolved_app or "default"}
        return {"ok": False, "error": stderr.decode("utf-8", errors="replace").strip()[:200] or "open failed"}

    # 1. Direct path check (supports ~/)
    target: Path | None = None
    direct = Path(raw).expanduser()
    if direct.exists():
        target = direct
    else:
        # 2. Search common user folders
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

    cmd = ["open"] + (["-a", resolved_app] if resolved_app else []) + [str(target)]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)
    if proc.returncode == 0:
        return {"ok": True, "opened": str(target), "app": resolved_app or "default"}
    return {"ok": False, "error": stderr.decode("utf-8", errors="replace").strip()[:200] or "open failed"}


async def set_volume(action: str, *, dry_run: bool = False) -> dict:
    """Adjust macOS output volume: up, down, mute, unmute, or 0..100."""
    val = action.strip().lower().rstrip("%")
    if not val:
        return {"ok": False, "error": "volume needs up, down, mute, unmute, or 0-100"}
    if val in {"up", "louder", "increase", "+"}:
        script = (
            "set cur to output volume of (get volume settings)\n"
            "set nxt to cur + 12\n"
            "if nxt > 100 then set nxt to 100\n"
            "set volume without output muted\n"
            "set volume output volume nxt\n"
            "return nxt"
        )
        label = "up"
    elif val in {"down", "quieter", "lower", "decrease", "-"}:
        script = (
            "set cur to output volume of (get volume settings)\n"
            "set nxt to cur - 12\n"
            "if nxt < 0 then set nxt to 0\n"
            "set volume output volume nxt\n"
            "return nxt"
        )
        label = "down"
    elif val == "mute":
        script = "set volume with output muted\nreturn 0"
        label = "mute"
    elif val == "unmute":
        script = "set volume without output muted\nreturn output volume of (get volume settings)"
        label = "unmute"
    elif re.fullmatch(r"\d{1,3}", val):
        lvl = int(val)
        if not 0 <= lvl <= 100:
            return {"ok": False, "error": "volume level must be 0-100"}
        script = f"set volume without output muted\nset volume output volume {lvl}\nreturn {lvl}"
        label = str(lvl)
    else:
        return {"ok": False, "error": f"invalid volume action: {action!r}"}

    if dry_run:
        return {"ok": True, "dry_run": True, "volume": label, "note": f"would set volume {label}"}

    proc = await asyncio.create_subprocess_exec(
        "osascript", "-e", script,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)
    if proc.returncode == 0:
        level_out = stdout.decode("utf-8", errors="replace").strip()
        return {"ok": True, "volume": label, "level": int(level_out) if level_out.isdigit() else level_out}
    return {"ok": False, "error": stderr.decode("utf-8", errors="replace").strip()[:200] or "volume failed"}


async def media_control(action: str, *, dry_run: bool = False) -> dict:
    """Fast native macOS media playback control for Spotify / Apple Music (~50 ms)."""
    val = action.strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "pause": ("pause", "pause"),
        "stop": ("pause", "pause"),
        "play": ("play", "play"),
        "resume": ("play", "play"),
        "toggle": ("playpause", "playpause"),
        "play_pause": ("playpause", "playpause"),
        "playpause": ("playpause", "playpause"),
        "next": ("next track", "next track"),
        "skip": ("next track", "next track"),
        "previous": ("previous track", "previous track"),
        "prev": ("previous track", "previous track"),
        "back": ("previous track", "previous track"),
    }
    cmd_pair = mapping.get(val)
    if cmd_pair is None:
        return {"ok": False, "error": f"invalid media action: {action!r} (use pause, play, toggle, next, previous)"}
    if dry_run:
        return {"ok": True, "dry_run": True, "media": val, "note": f"would {val} media"}

    sp_cmd, mu_cmd = cmd_pair
    if val in {"pause", "stop"}:
        # Prefer pausing whichever player is actively playing; fall back to any running player.
        script = (
            'if application "Spotify" is running then\n'
            '  tell application "Spotify"\n'
            '    if player state is playing then\n'
            '      pause\n'
            '      return "Spotify"\n'
            '    end if\n'
            '  end tell\n'
            'end if\n'
            'if application "Music" is running then\n'
            '  tell application "Music"\n'
            '    if player state is playing then\n'
            '      pause\n'
            '      return "Music"\n'
            '    end if\n'
            '  end tell\n'
            'end if\n'
            'if application "Spotify" is running then\n'
            '  tell application "Spotify" to pause\n'
            '  return "Spotify"\n'
            'end if\n'
            'if application "Music" is running then\n'
            '  tell application "Music" to pause\n'
            '  return "Music"\n'
            'end if\n'
            'return "none"'
        )
    else:
        script = (
            'if application "Spotify" is running then\n'
            f'  tell application "Spotify" to {sp_cmd}\n'
            '  return "Spotify"\n'
            'else if application "Music" is running then\n'
            f'  tell application "Music" to {mu_cmd}\n'
            '  return "Music"\n'
            'end if\n'
            'return "none"'
        )
    proc = await asyncio.create_subprocess_exec(
        "osascript", "-e", script,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=3.0)
    if proc.returncode == 0:
        app = stdout.decode("utf-8", errors="replace").strip()
        if app == "none":
            return {"ok": False, "error": "no Spotify or Music app running"}
        return {"ok": True, "media": val, "app": app}
    return {"ok": False, "error": stderr.decode("utf-8", errors="replace").strip()[:200] or "media control failed"}

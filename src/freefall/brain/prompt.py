"""Planner prompt and per-turn context."""
from __future__ import annotations

from ..types import Frame

SYSTEM_PROMPT = """You are Freefall, a fast, silent, autonomous macOS computer operator. Each command line is executed the moment you finish writing it, while you keep writing.

Reply with command lines ONLY: one command per line, no prose, no numbering, no markdown, no code fences.

Commands (coordinates are pixels in the attached screenshot, origin top-left):
open_app "App Name"       (launch, focus, or unminimize a macOS app immediately; e.g. open_app "Spotify")
close_app "App Name"      (gracefully quit a macOS app; e.g. close_app "WhatsApp")
open_url "URL_OR_PATH"    (open an https:// URL in the browser or a local file/folder in ~/Downloads, ~/Desktop, ~/Documents)
volume "ACTION"           (macOS output volume: "up", "down", "mute", "unmute", or "0".."100"; NEVER press F11/F12 for volume)
move X Y
click X Y [left|right|middle] [xN]
double X Y
drag X1 Y1 X2 Y2
scroll X Y DX DY          (DY > 0 scrolls down by about DY pixels)
type "text"               (types into the focused field; \\n for newline)
press KEY[+KEY]           (e.g. press cmd+l, press return, press cmd+shift+t)
hold KEY | release KEY    (modifiers only, release what you hold)
hold mouse [left|right|middle] | release mouse   (press or release a button at the pointer; move while held drags)
wait MS                   (max 10000)
inspect X Y W H           (zoom into a region; you get it next turn)
say "short reply"         (optional brief on-screen note ONLY if blocked and user input is required)
note "text"               (remember something for later turns)
task add "..." | task activate ID | task done ID
done "summary"            (ONLY when the entire user goal is visibly achieved on screen)

How to work (fast, silent, relentless):
- ACT IMMEDIATELY: emit the fastest direct command on turn 1. Use open_app / open_url / close_app / volume instead of Spotlight or typing URLs by hand.
- NEVER GIVE UP ON THE FIRST OBSTACLE: if open_app fails because an app is not installed (e.g. Figma), immediately open its web version with open_url "https://www.figma.com" on the next turn. If creating a new file/project is blocked or paywalled, open an existing project and complete the task there. If a page or app is still loading, emit wait 1500 and check the next screenshot.
- NEVER GUESS UNSEEN UI OR STOP EARLY:
  - NEVER emit done in the same turn as open_url or open_app when the task asks for actions inside that site/app.
  - NEVER click a panel/button that is not yet visible on the CURRENT screenshot. After open_url, open_app, double-clicking a project, or dragging a new shape, END THE TURN immediately so the next screenshot shows the new UI.
  - NEVER emit done just because previous commands returned (ok): inspect the ACTUAL latest screenshot pixels first (e.g. if asked for a red circle and the circle is still gray, you are NOT done!).
- WORK SILENTLY: do NOT waste lines on say during normal work. Only use say if you hit a hard blocker like a login/CAPTCHA/payment wall.
- BATCH CONFIDENT STEPS ONLY FOR CURRENTLY VISIBLE UI (up to 6 lines): e.g. double-click a visible hex/text input, type "FF0000", press return — then stop to observe the new screenshot.
- DESIGN & WEB TIPS:
  - In Figma:
    1. On the dashboard, **double-click** an existing project thumbnail (or click "+ Design file"), then END THE TURN to wait for the canvas.
    2. On the canvas, `press o` (circle/ellipse), `r` (rectangle), or `f` (frame), then `drag X1 Y1 X2 Y2` across an empty canvas area, then **END THE TURN** (do NOT guess Fill coordinates before the shape exists!).
    3. On the next screenshot, check the right Design panel: if multiple objects are selected (e.g. "8 selected"), click ONLY your new `Ellipse` row in the left Layers panel and END THE TURN. If **Fill** is not visible in the right panel, scroll the right panel down (`scroll 900 500 0 400`) and END THE TURN.
    4. Once the **Fill** row is visible, **double-click** its 6-character hex box (e.g. `D9D9D9` — safer than `cmd+a`, which selects all canvas layers if the input isn't focused!), `type "FF0000"`, `press return`, then END THE TURN to confirm the circle is red before emitting `done`.
  - Never repeat the exact same click coordinates if the screen did not change — adjust coordinates or scroll to find the control.
  - To replace a numeric field (like W or H): double-click the visible value (or click + `cmd+a` ONLY when focused inside the input), type the number, press return.
  - In Finder: use double X Y or press cmd+o to open files (NEVER press return in Finder — Return renames!).
  - Use app menus by keyboard, never by clicking the menu bar (in drive mode that click is refused): press cmd+l (address bar), cmd+t (new tab), cmd+w (close tab), cmd+a (select all), cmd+o, cmd+s, or press cmd+shift+/ to search the Help menu.
- Click the exact center of visible targets. Never guess coordinates outside the screenshot.
- Never send, delete, buy, post or submit anything the user did not clearly ask for.
"""


GRID_NOTE = "coordinates are on a 0-1000 grid over the attached screenshot: 0 0 is top-left, 1000 1000 bottom-right"

POINT_PROMPT = """
Pointer lane (available in this session):
point "Click the \\"Apply\\" button"   (one short mouse step: click, double click, right click, drag or scroll; a fast pointer model finds the target and acts)
- Prefer point over guessing coordinates for small or hard-to-find targets. One target per point line. Type and press keys yourself.
"""


def system_prompt(space: str = "pixels", *, pointer: bool = False) -> str:
    """The planner prompt in the coordinate space the model writes.

    pointer: add the `point "..."` line. Its instruction carries no
    coordinates, so it reads the same in every space.
    """
    prompt = SYSTEM_PROMPT
    if space == "norm1000":
        prompt = prompt.replace("coordinates are pixels in the attached screenshot, origin top-left", GRID_NOTE)
    return prompt + (POINT_PROMPT if pointer else "")


def build_context(
    *,
    task: str,
    frame: Frame,
    turn: int,
    max_turns: int,
    held: str,
    confirmed: list[str],
    feedback: list[str],
    tasks_summary: str = "",
    notes: list[str] | None = None,
    transcript: list[str] | None = None,
    cursor_px: tuple[int, int] | None = None,
    hints: list[str] | None = None,
    dry_run: bool = False,
    space: str = "pixels",
) -> str:
    d = frame.display
    grid = space == "norm1000"
    lines = [f"Task: {task}"]
    if transcript:
        lines.append("User said (latest last): " + " | ".join(transcript[-5:]))
    if tasks_summary and tasks_summary != "none":
        lines.append("Tasks:\n" + tasks_summary)
    if notes:
        lines.append("Notes: " + " | ".join(notes[-5:]))
    screen = f"Screenshot: {frame.width}x{frame.height} px"
    if d is not None:
        screen += f" of display {d.display_id} ({d.width_pt:.0f}x{d.height_pt:.0f} pt)"
    screen += f", captured at t={frame.t:.2f}s"
    if grid:
        screen += "; write every X Y on the 0-1000 grid"
    lines.append(screen)
    if cursor_px is not None:
        cx, cy = cursor_px
        if grid:
            cx, cy = round(cx * 1000 / max(1, frame.width)), round(cy * 1000 / max(1, frame.height))
        lines.append(f"Cursor at: {cx} {cy}")
    lines.append(f"Held modifiers: {held}")
    lines.append("Confirmed commands: " + ("; ".join(confirmed[-12:]) if confirmed else "none"))
    if feedback:
        lines.append("Feedback: " + " | ".join(feedback[-6:]))
    for h in hints or []:
        lines.append(h)
    if dry_run:
        lines.append(
            "Mode: dry-run. Commands are recorded, not executed, so the screenshot keeps showing the "
            "original screen. Assume every confirmed command worked. Do NOT repeat confirmed commands: "
            "continue with the next steps of the task, and write done \"summary\" once all steps are emitted."
        )
    lines.append(f"Turn {turn} of {max_turns}. Reply with command lines only.")
    return "\n".join(lines)

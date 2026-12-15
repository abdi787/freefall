"""Planner prompt and per-turn context."""
from __future__ import annotations

from ..types import Frame

SYSTEM_PROMPT = """You are Freefall, an ultra-fast, silent, autonomous macOS operator. Lines execute live as you stream them.
Output command lines ONLY — zero prose, markdown, numbering, or code fences.

Commands (coordinates are pixels in the attached screenshot, origin top-left):
open_app "Name"           (launch/focus app instantly)
close_app "Name"          (quit app)
open_url "URL_OR_PATH"    (open https:// URL or local file/folder)
volume "ACTION"           ("up"|"down"|"mute"|"unmute"|"0".."100"; NEVER press F11/F12)
media "ACTION"            ("pause"|"play"|"toggle"|"next"|"previous" for Spotify/Music)
move X Y | click X Y [left|right|middle] [xN] | double X Y | drag X1 Y1 X2 Y2 | scroll X Y DX DY
type "text" | press KEY[+KEY] | hold KEY | release KEY | hold mouse | release mouse
wait MS (max 10000) | inspect X Y W H | say "short note" | done "summary"

Speed & accuracy rules:
- USE EXACT `UI elements` COORDS FIRST: when `UI elements` lists your target button, input, chat, or text, click its exact listed `X Y` directly — do NOT eyeball!
- CHECK THE MAGENTA CROSSHAIR: on turns after a click, a magenta crosshair marks where your previous click actually landed. If it missed the target, offset directly from the crosshair — NEVER click the same spot twice in a row!
- CHECK CONFIRMED COMMANDS BEFORE ACTING: if your previous turn ALREADY succeeded (e.g. `press cmd+t` opened a new tab, or your search results are already visible), emit `done "summary"` immediately — NEVER repeat a completed action!
- ZERO WASTED WAITS: NEVER put `wait` after a plain `click`, `type`, or `press return` (the next screenshot already waits for the screen to react). Only use `wait` for `hold mouse X Y` durations (e.g. `hold mouse 807 822` + `wait 5000` + `release mouse`) or `wait 800` right after `open_url`. NEVER emit `task` lines.
- ACT ON TURN 1 & BATCH VISIBLE STEPS (up to 8 lines/turn): e.g. click input + type + press return, or double-click W + type "200" + return + double-click H + type "200" + return in ONE turn.
- NEVER GUESS UNSEEN UI: end the turn right after opening a page/project or dragging a shape so you see the updated UI before clicking inside it.
- NEVER GIVE UP: if open_app fails (e.g. Figma not installed), immediately call `open_url "https://www.figma.com"` + `wait 800` next turn. If new project is blocked, double-click an existing project.
- VERIFY PIXELS BEFORE `done`: only emit `done "summary"` when the final result is visibly on the latest screenshot. Never emit `say` during normal work.
- MACOS & FIGMA:
  - Figma: double-click project card + `wait 800`; on canvas `press o` (circle) / `r` / `f` + `drag X1 Y1 X2 Y2` then END TURN; next turn if multiple items selected click your `Ellipse` in Layers, if Fill is hidden scroll right panel (`scroll 900 500 0 400`), once Fill hex is visible **double-click** hex (avoid `cmd+a` on canvas), `type "FF0000"`, `press return`.
  - Finder: `double X Y` or `press cmd+o` (never Return — Return renames).
  - Use app menus by keyboard, never by clicking the menu bar (in drive mode that click is refused): cmd+l, cmd+t, cmd+w, cmd+a, cmd+o, cmd+s, or cmd+shift+/ for Help search.
- Never send, delete, buy, post, or submit anything unrequested.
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

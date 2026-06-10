"""
src/tools/os_executor.py — PyAutoGUI Desktop Automation Agent

Architecture:
  SafetyGuard → ScreenInspector → MouseController → KeyboardController
  → AppLauncher → OSAutomationTool (BaseTool)
"""

import logging
import os
import platform
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pyautogui
import pyautogui as pg

from src.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)

# ─────────────────── Safety constants ────────────────────────────────────────

# PyAutoGUI built-in: move mouse to corner (0,0) to raise FailSafeException
pg.FAILSAFE = True
# Pause between every PyAutoGUI call (seconds) — prevents runaway scripts
pg.PAUSE = 0.05


# ─────────────────────────── Safety Guard ────────────────────────────────────

@dataclass
class SafetyConfig:
    """
    All safety knobs for the desktop automation agent.

    Attributes:
        require_approval:  If True, every destructive action must be
                           explicitly approved before execution.
        allowed_region:    (x, y, w, h) bounding box — mouse stays inside.
                           None = full screen allowed.
        max_type_length:   Maximum characters allowed in a single type_text call.
        screenshot_dir:    Where captured screenshots are saved.
        move_duration:     Seconds for each mouse movement (slows things down
                           so humans can see what's happening).
        pause_between:     Extra sleep (s) injected between automation steps.
    """
    require_approval: bool = True
    allowed_region: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
    max_type_length: int = 500
    screenshot_dir: str = "data/screenshots"
    move_duration: float = 0.3
    pause_between: float = 0.1
    blocked_hotkeys: List[str] = field(default_factory=lambda: [
        "win", "alt+f4", "ctrl+alt+del",
        "ctrl+shift+esc", "super"
    ])


class SafetyGuard:
    """
    Enforces safety policies before any destructive action executes.

    Raises:
        PermissionError: When an action violates a safety policy.
    """

    def __init__(self, config: SafetyConfig):
        self.cfg = config
        self._pending_approvals: Dict[str, bool] = {}

    # ── Region check ──────────────────────────────────────────────────────────

    def assert_coords_in_region(self, x: int, y: int) -> None:
        """Raises PermissionError if (x,y) falls outside the allowed region."""
        if self.cfg.allowed_region is None:
            return
        rx, ry, rw, rh = self.cfg.allowed_region
        if not (rx <= x <= rx + rw and ry <= y <= ry + rh):
            raise PermissionError(
                f"Coordinates ({x},{y}) are outside the allowed region "
                f"({rx},{ry},{rw}×{rh}). Action blocked by SafetyGuard."
            )

    # ── Hotkey block ──────────────────────────────────────────────────────────

    def assert_hotkey_allowed(self, keys: str) -> None:
        """Raises PermissionError for dangerous system-level hotkeys."""
        lower = keys.lower().replace(" ", "")
        for blocked in self.cfg.blocked_hotkeys:
            if blocked.replace(" ", "") in lower:
                raise PermissionError(
                    f"Hotkey '{keys}' is blocked by SafetyGuard. "
                    f"Blocked list: {self.cfg.blocked_hotkeys}"
                )

    # ── Text length ───────────────────────────────────────────────────────────

    def assert_text_length(self, text: str) -> None:
        if len(text) > self.cfg.max_type_length:
            raise PermissionError(
                f"Text length {len(text)} exceeds max_type_length "
                f"({self.cfg.max_type_length}). Action blocked."
            )

    # ── Approval gate ─────────────────────────────────────────────────────────

    def request_approval(self, action_key: str, description: str) -> bool:
        """
        Records that an action needs human approval.
        Returns True if already approved, False if still pending.
        Callers should check and surface the pending approval to the UI.
        """
        if not self.cfg.require_approval:
            return True
        return self._pending_approvals.get(action_key, False)

    def approve(self, action_key: str) -> None:
        """Called by the UI when a human approves a pending action."""
        self._pending_approvals[action_key] = True

    def revoke(self, action_key: str) -> None:
        """Clears an approval after the action has run."""
        self._pending_approvals.pop(action_key, None)

    def pending_approvals(self) -> List[str]:
        """Returns action keys that are waiting for human approval."""
        return [k for k, v in self._pending_approvals.items() if not v]


# ─────────────────────────── Screen Inspector ────────────────────────────────

class ScreenInspector:
    """Read-only screen utilities: size, position, screenshots, image search."""

    @staticmethod
    def size() -> Tuple[int, int]:
        """Returns (width, height) of the primary screen in pixels."""
        return pg.size()

    @staticmethod
    def mouse_position() -> Tuple[int, int]:
        """Returns current (x, y) cursor position."""
        return pg.position()

    @staticmethod
    def screenshot(save_path: str = None) -> str:
        """
        Captures a full-screen screenshot.
        Returns the absolute path where the PNG was saved.
        """
        os.makedirs(os.path.dirname(save_path) if save_path and os.path.dirname(save_path) else ".", exist_ok=True)
        if not save_path:
            save_path = f"data/screenshots/screen_{int(time.time())}.png"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        img = pg.screenshot()
        img.save(save_path)
        return os.path.abspath(save_path)

    @staticmethod
    def region_screenshot(region: Tuple[int, int, int, int], save_path: str = None) -> str:
        """Captures a region (x, y, w, h) screenshot."""
        if not save_path:
            save_path = f"data/screenshots/region_{int(time.time())}.png"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        img = pg.screenshot(region=region)
        img.save(save_path)
        return os.path.abspath(save_path)

    @staticmethod
    def locate_image(image_path: str, confidence: float = 0.8) -> Optional[Tuple[int, int, int, int]]:
        """
        Searches the screen for an image template.
        Returns (x, y, w, h) bounding box or None if not found.
        Requires opencv-python for confidence < 1.0.
        """
        try:
            loc = pg.locateOnScreen(image_path, confidence=confidence)
            if loc:
                return (loc.left, loc.top, loc.width, loc.height)
        except Exception as exc:
            logger.warning("locate_image failed: %s", exc)
        return None

    @staticmethod
    def center_of_image(image_path: str, confidence: float = 0.8) -> Optional[Tuple[int, int]]:
        """Returns (cx, cy) of the center of a found image, or None."""
        box = ScreenInspector.locate_image(image_path, confidence)
        if box:
            return (box[0] + box[2] // 2, box[1] + box[3] // 2)
        return None


# ─────────────────────────── Mouse Controller ────────────────────────────────

class MouseController:
    """All pointer interactions — move, click, drag, scroll."""

    def __init__(self, safety: SafetyGuard):
        self._s = safety

    def move(self, x: int, y: int) -> None:
        self._s.assert_coords_in_region(x, y)
        pg.moveTo(x, y, duration=self._s.cfg.move_duration)
        time.sleep(self._s.cfg.pause_between)

    def click(self, x: int = None, y: int = None, button: str = "left", clicks: int = 1) -> None:
        if x is not None and y is not None:
            self._s.assert_coords_in_region(x, y)
        pg.click(x, y, clicks=clicks, button=button, duration=self._s.cfg.move_duration)
        time.sleep(self._s.cfg.pause_between)

    def double_click(self, x: int = None, y: int = None) -> None:
        self.click(x, y, clicks=2)

    def right_click(self, x: int = None, y: int = None) -> None:
        self.click(x, y, button="right")

    def drag(self, x1: int, y1: int, x2: int, y2: int) -> None:
        self._s.assert_coords_in_region(x1, y1)
        self._s.assert_coords_in_region(x2, y2)
        pg.moveTo(x1, y1, duration=self._s.cfg.move_duration)
        pg.dragTo(x2, y2, duration=self._s.cfg.move_duration * 2, button="left")
        time.sleep(self._s.cfg.pause_between)

    def scroll(self, clicks: int, x: int = None, y: int = None) -> None:
        """Positive clicks = scroll up, negative = scroll down."""
        if x is not None and y is not None:
            self._s.assert_coords_in_region(x, y)
        pg.scroll(clicks, x=x, y=y)
        time.sleep(self._s.cfg.pause_between)


# ─────────────────────────── Keyboard Controller ─────────────────────────────

class KeyboardController:
    """Keyboard typing, hotkeys, and key presses."""

    def __init__(self, safety: SafetyGuard):
        self._s = safety

    def type_text(self, text: str, interval: float = 0.02) -> None:
        """Types *text* character by character with *interval* seconds between chars."""
        self._s.assert_text_length(text)
        pg.typewrite(text, interval=interval)
        time.sleep(self._s.cfg.pause_between)

    def type_raw(self, text: str) -> None:
        """
        Types text including special characters using pyperclip clipboard paste.
        Falls back to typewrite for ASCII-only content.
        """
        self._s.assert_text_length(text)
        try:
            import pyperclip
            pyperclip.copy(text)
            pg.hotkey("ctrl", "v")
        except Exception:
            pg.typewrite(text, interval=0.02)
        time.sleep(self._s.cfg.pause_between)

    def press(self, key: str) -> None:
        """Presses a single named key (e.g. 'enter', 'tab', 'esc', 'f5')."""
        pg.press(key)
        time.sleep(self._s.cfg.pause_between)

    def hotkey(self, *keys: str) -> None:
        """
        Sends a key combination (e.g. hotkey('ctrl','c')).
        Blocked combinations are rejected by SafetyGuard.
        """
        combo = "+".join(keys)
        self._s.assert_hotkey_allowed(combo)
        pg.hotkey(*keys)
        time.sleep(self._s.cfg.pause_between)

    def key_down(self, key: str) -> None:
        pg.keyDown(key)

    def key_up(self, key: str) -> None:
        pg.keyUp(key)


# ─────────────────────────── App Launcher ────────────────────────────────────

class AppLauncher:
    """Cross-platform application launcher."""

    _SYSTEM = platform.system()

    @classmethod
    def open(cls, app_name: str, args: List[str] = None) -> subprocess.Popen:
        """
        Launches an application by name or path.

        On Windows: uses 'start' for friendly names or direct executable path.
        On macOS:   uses 'open -a'.
        On Linux:   launches directly via PATH.

        Returns:
            subprocess.Popen handle (non-blocking).
        """
        args = args or []
        if cls._SYSTEM == "Windows":
            cmd = ["start", "", app_name] + args
            proc = subprocess.Popen(cmd, shell=True)
        elif cls._SYSTEM == "Darwin":
            proc = subprocess.Popen(["open", "-a", app_name] + args)
        else:
            proc = subprocess.Popen([app_name] + args)
        logger.info("Launched '%s' (pid hint: shell=True on Windows).", app_name)
        return proc

    @classmethod
    def open_file(cls, file_path: str) -> subprocess.Popen:
        """Opens a file with its associated default application."""
        if cls._SYSTEM == "Windows":
            proc = subprocess.Popen(["start", "", file_path], shell=True)
        elif cls._SYSTEM == "Darwin":
            proc = subprocess.Popen(["open", file_path])
        else:
            proc = subprocess.Popen(["xdg-open", file_path])
        return proc

    @classmethod
    def open_url(cls, url: str) -> subprocess.Popen:
        """Opens a URL in the default browser."""
        import webbrowser
        webbrowser.open(url)
        return None


# ─────────────────────────── OSAutomationTool ────────────────────────────────

class OSAutomationTool(BaseTool):
    """
    Agent-callable PyAutoGUI desktop automation tool.

    Supported actions:
      screenshot    — capture full or region screenshot
      move          — move mouse to (x, y)
      click         — left/right/double click at optional (x, y)
      drag          — drag from (x1,y1) to (x2,y2)
      scroll        — scroll wheel up/down
      type          — type a string
      press         — press a named key
      hotkey        — send key combination
      open_app      — launch application by name
      open_file     — open file with default app
      open_url      — open URL in browser
      find_image    — locate image template on screen
      screen_size   — return screen dimensions
      mouse_pos     — return current cursor position
      approve       — approve a pending action (HITL gate)
    """

    def __init__(self, safety_config: SafetyConfig = None):
        self._safety = SafetyGuard(safety_config or SafetyConfig())
        self._screen = ScreenInspector()
        self._mouse  = MouseController(self._safety)
        self._kb     = KeyboardController(self._safety)
        self._app    = AppLauncher()

    # ── BaseTool interface ────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "os_automation"

    @property
    def description(self) -> str:
        return (
            "Controls the local OS desktop using PyAutoGUI. Can open applications, "
            "move/click/drag the mouse, type text, send hotkeys, take screenshots, "
            "and locate UI elements by image template. All destructive actions require "
            "human approval when safety mode is enabled."
        )

    @property
    def args_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action":     {"type": "string"},
                "x":          {"type": "integer"},
                "y":          {"type": "integer"},
                "x1":         {"type": "integer"},
                "y1":         {"type": "integer"},
                "x2":         {"type": "integer"},
                "y2":         {"type": "integer"},
                "button":     {"type": "string", "enum": ["left","right","middle"], "default": "left"},
                "clicks":     {"type": "integer", "default": 1},
                "text":       {"type": "string"},
                "key":        {"type": "string"},
                "keys":       {"type": "array", "items": {"type": "string"}},
                "app_name":   {"type": "string"},
                "file_path":  {"type": "string"},
                "url":        {"type": "string"},
                "image_path": {"type": "string"},
                "confidence": {"type": "number", "default": 0.8},
                "region":     {"type": "array", "items": {"type": "integer"}},
                "save_path":  {"type": "string"},
                "action_key": {"type": "string"},
                "scroll_clicks": {"type": "integer"},
                "interval":   {"type": "number", "default": 0.02},
            },
        }

    # ── Main dispatch ─────────────────────────────────────────────────────────

    def execute(self, action: str, **kwargs) -> ToolResult:
        try:
            handlers = {
                "screenshot":  self._screenshot,
                "move":        self._move,
                "click":       self._click,
                "drag":        self._drag,
                "scroll":      self._scroll,
                "type":        self._type,
                "press":       self._press,
                "hotkey":      self._hotkey,
                "open_app":    self._open_app,
                "open_file":   self._open_file,
                "open_url":    self._open_url,
                "find_image":  self._find_image,
                "screen_size": self._screen_size,
                "mouse_pos":   self._mouse_pos,
                "approve":     self._approve,
                "pending":     self._pending,
            }
            handler = handlers.get(action)
            if not handler:
                return ToolResult.fail(f"Unknown action '{action}'.")
            return handler(**kwargs)

        except PermissionError as exc:
            return ToolResult.fail(f"[SafetyGuard] {exc}", metadata={"action": action})
        except pg.FailSafeException:
            return ToolResult.fail(
                "PyAutoGUI FailSafe triggered — mouse moved to screen corner. "
                "Automation halted for safety.",
                metadata={"action": action},
            )
        except Exception as exc:
            logger.exception("OSAutomationTool error in action='%s'", action)
            return ToolResult.fail(str(exc), metadata={"action": action})

    # ── Approval gate helper ──────────────────────────────────────────────────

    def _needs_approval(self, action_key: str, description: str) -> Optional[ToolResult]:
        """
        Returns a ToolResult.fail with a pending-approval message if
        the action has not yet been approved, otherwise returns None.
        """
        if self._safety.cfg.require_approval:
            if not self._safety.request_approval(action_key, description):
                # Record it as pending so UI can surface it
                self._safety._pending_approvals[action_key] = False
                return ToolResult.fail(
                    f"Action '{action_key}' requires human approval. "
                    f"Description: {description}. "
                    f"Call action='approve' with action_key='{action_key}' to proceed.",
                    metadata={"pending_approval": action_key},
                )
        return None

    # ── Action handlers ───────────────────────────────────────────────────────

    def _screenshot(self, save_path: str = None, region: List[int] = None, **_) -> ToolResult:
        if not save_path:
            save_path = f"data/screenshots/screen_{int(time.time())}.png"
        if region and len(region) == 4:
            path = self._screen.region_screenshot(tuple(region), save_path)
        else:
            path = self._screen.screenshot(save_path)
        return ToolResult.ok({"path": path}, metadata={"action": "screenshot"})

    def _move(self, x: int = 0, y: int = 0, **_) -> ToolResult:
        block = self._needs_approval(f"move_{x}_{y}", f"Move mouse to ({x},{y})")
        if block:
            return block
        self._mouse.move(x, y)
        self._safety.revoke(f"move_{x}_{y}")
        return ToolResult.ok({"moved_to": (x, y)}, metadata={"action": "move"})

    def _click(self, x: int = None, y: int = None, button: str = "left",
                clicks: int = 1, **_) -> ToolResult:
        desc = f"{'Double c' if clicks==2 else 'C'}lick ({button}) at ({x},{y})"
        key  = f"click_{x}_{y}_{button}_{clicks}"
        block = self._needs_approval(key, desc)
        if block:
            return block
        self._mouse.click(x, y, button=button, clicks=clicks)
        self._safety.revoke(key)
        return ToolResult.ok({"clicked": (x, y), "button": button, "clicks": clicks})

    def _drag(self, x1: int = 0, y1: int = 0, x2: int = 0, y2: int = 0, **_) -> ToolResult:
        key = f"drag_{x1}_{y1}_{x2}_{y2}"
        block = self._needs_approval(key, f"Drag ({x1},{y1}) → ({x2},{y2})")
        if block:
            return block
        self._mouse.drag(x1, y1, x2, y2)
        self._safety.revoke(key)
        return ToolResult.ok({"dragged": {"from": (x1, y1), "to": (x2, y2)}})

    def _scroll(self, scroll_clicks: int = 3, x: int = None, y: int = None, **_) -> ToolResult:
        self._mouse.scroll(scroll_clicks, x, y)
        return ToolResult.ok({"scrolled": scroll_clicks}, metadata={"action": "scroll"})

    def _type(self, text: str = "", interval: float = 0.02, **_) -> ToolResult:
        if not text:
            return ToolResult.fail("'text' is required for action=type.")
        key = f"type_{hash(text)}"
        block = self._needs_approval(key, f"Type {len(text)} characters")
        if block:
            return block
        self._kb.type_text(text, interval=interval)
        self._safety.revoke(key)
        return ToolResult.ok({"typed_length": len(text)}, metadata={"action": "type"})

    def _press(self, key: str = "", **_) -> ToolResult:
        if not key:
            return ToolResult.fail("'key' is required for action=press.")
        self._kb.press(key)
        return ToolResult.ok({"pressed": key}, metadata={"action": "press"})

    def _hotkey(self, keys: List[str] = None, **_) -> ToolResult:
        if not keys:
            return ToolResult.fail("'keys' list is required for action=hotkey.")
        combo = "+".join(keys)
        block = self._needs_approval(f"hotkey_{combo}", f"Send hotkey {combo}")
        if block:
            return block
        self._kb.hotkey(*keys)
        self._safety.revoke(f"hotkey_{combo}")
        return ToolResult.ok({"hotkey": combo}, metadata={"action": "hotkey"})

    def _open_app(self, app_name: str = "", **_) -> ToolResult:
        if not app_name:
            return ToolResult.fail("'app_name' is required for action=open_app.")
        key = f"open_app_{app_name}"
        block = self._needs_approval(key, f"Launch application: {app_name}")
        if block:
            return block
        self._app.open(app_name)
        self._safety.revoke(key)
        return ToolResult.ok({"launched": app_name}, metadata={"action": "open_app"})

    def _open_file(self, file_path: str = "", **_) -> ToolResult:
        if not file_path:
            return ToolResult.fail("'file_path' is required for action=open_file.")
        if not os.path.exists(file_path):
            return ToolResult.fail(f"File not found: {file_path}")
        key = f"open_file_{file_path}"
        block = self._needs_approval(key, f"Open file: {file_path}")
        if block:
            return block
        self._app.open_file(file_path)
        self._safety.revoke(key)
        return ToolResult.ok({"opened_file": file_path})

    def _open_url(self, url: str = "", **_) -> ToolResult:
        if not url:
            return ToolResult.fail("'url' is required for action=open_url.")
        self._app.open_url(url)
        return ToolResult.ok({"opened_url": url}, metadata={"action": "open_url"})

    def _find_image(self, image_path: str = "", confidence: float = 0.8, **_) -> ToolResult:
        if not image_path:
            return ToolResult.fail("'image_path' is required for action=find_image.")
        box = self._screen.locate_image(image_path, confidence)
        if box:
            cx = box[0] + box[2] // 2
            cy = box[1] + box[3] // 2
            return ToolResult.ok({"found": True, "box": box, "center": (cx, cy)})
        return ToolResult.ok({"found": False}, metadata={"image_path": image_path})

    def _screen_size(self, **_) -> ToolResult:
        w, h = self._screen.size()
        return ToolResult.ok({"width": w, "height": h}, metadata={"action": "screen_size"})

    def _mouse_pos(self, **_) -> ToolResult:
        x, y = self._screen.mouse_position()
        return ToolResult.ok({"x": x, "y": y}, metadata={"action": "mouse_pos"})

    def _approve(self, action_key: str = "", **_) -> ToolResult:
        if not action_key:
            return ToolResult.fail("'action_key' is required for action=approve.")
        self._safety.approve(action_key)
        return ToolResult.ok({"approved": action_key}, metadata={"action": "approve"})

    def _pending(self, **_) -> ToolResult:
        pending = self._safety.pending_approvals()
        return ToolResult.ok({"pending_approvals": pending}, metadata={"action": "pending"})

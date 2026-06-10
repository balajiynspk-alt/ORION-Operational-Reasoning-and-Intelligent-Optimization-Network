"""tests/test_os_executor.py — Mocked unit tests for OSAutomationTool."""

import os
import unittest
import pyautogui as pg
from unittest.mock import MagicMock, patch, call

from src.tools.base import BaseTool, ToolResult
from src.tools.os_executor import (
    SafetyConfig, SafetyGuard,
    ScreenInspector, MouseController, KeyboardController, AppLauncher,
    OSAutomationTool,
)


# ─────────────────────── SafetyConfig / SafetyGuard ──────────────────────────

class TestSafetyConfig(unittest.TestCase):
    def test_defaults(self):
        cfg = SafetyConfig()
        self.assertTrue(cfg.require_approval)
        self.assertIsNone(cfg.allowed_region)
        self.assertEqual(cfg.max_type_length, 500)

    def test_custom(self):
        cfg = SafetyConfig(require_approval=False, allowed_region=(0, 0, 800, 600))
        self.assertFalse(cfg.require_approval)
        self.assertEqual(cfg.allowed_region, (0, 0, 800, 600))


class TestSafetyGuard(unittest.TestCase):
    def setUp(self):
        self.guard = SafetyGuard(SafetyConfig(allowed_region=(0, 0, 1000, 1000)))

    def test_coords_in_region_ok(self):
        self.guard.assert_coords_in_region(500, 500)   # should not raise

    def test_coords_outside_region_raises(self):
        with self.assertRaises(PermissionError):
            self.guard.assert_coords_in_region(1500, 500)

    def test_no_region_always_passes(self):
        guard = SafetyGuard(SafetyConfig(allowed_region=None))
        guard.assert_coords_in_region(99999, 99999)   # no error

    def test_blocked_hotkey_raises(self):
        with self.assertRaises(PermissionError):
            self.guard.assert_hotkey_allowed("alt+f4")

    def test_allowed_hotkey_passes(self):
        self.guard.assert_hotkey_allowed("ctrl+c")   # should not raise

    def test_text_too_long_raises(self):
        guard = SafetyGuard(SafetyConfig(max_type_length=5))
        with self.assertRaises(PermissionError):
            guard.assert_text_length("123456")

    def test_text_length_ok(self):
        guard = SafetyGuard(SafetyConfig(max_type_length=10))
        guard.assert_text_length("hello")   # no error

    def test_approval_flow(self):
        guard = SafetyGuard(SafetyConfig(require_approval=True))
        self.assertFalse(guard.request_approval("my_action", "desc"))
        guard.approve("my_action")
        self.assertTrue(guard.request_approval("my_action", "desc"))
        guard.revoke("my_action")
        self.assertFalse(guard.request_approval("my_action", "desc"))

    def test_pending_approvals(self):
        guard = SafetyGuard(SafetyConfig(require_approval=True))
        guard._pending_approvals["a1"] = False
        guard._pending_approvals["a2"] = True
        pending = guard.pending_approvals()
        self.assertIn("a1", pending)
        self.assertNotIn("a2", pending)

    def test_no_approval_needed_when_disabled(self):
        guard = SafetyGuard(SafetyConfig(require_approval=False))
        self.assertTrue(guard.request_approval("x", "y"))


# ─────────────────────── ScreenInspector ─────────────────────────────────────

class TestScreenInspector(unittest.TestCase):

    @patch("src.tools.os_executor.pg.size", return_value=(1920, 1080))
    def test_size(self, _):
        self.assertEqual(ScreenInspector.size(), (1920, 1080))

    @patch("src.tools.os_executor.pg.position", return_value=(100, 200))
    def test_mouse_position(self, _):
        self.assertEqual(ScreenInspector.mouse_position(), (100, 200))

    @patch("src.tools.os_executor.pg.screenshot")
    def test_screenshot_saves_file(self, mock_ss):
        import tempfile
        tmp = os.path.join(tempfile.mkdtemp(), "test.png")
        mock_img = MagicMock()
        mock_ss.return_value = mock_img
        path = ScreenInspector.screenshot(tmp)
        mock_img.save.assert_called_once_with(tmp)
        self.assertTrue(path.endswith("test.png"))

    @patch("src.tools.os_executor.pg.locateOnScreen")
    def test_locate_image_found(self, mock_locate):
        mock_locate.return_value = MagicMock(left=10, top=20, width=50, height=30)
        box = ScreenInspector.locate_image("icon.png", confidence=0.8)
        self.assertEqual(box, (10, 20, 50, 30))

    @patch("src.tools.os_executor.pg.locateOnScreen", return_value=None)
    def test_locate_image_not_found(self, _):
        self.assertIsNone(ScreenInspector.locate_image("missing.png"))


# ─────────────────────── MouseController ─────────────────────────────────────

class TestMouseController(unittest.TestCase):
    def setUp(self):
        self.guard = SafetyGuard(SafetyConfig(require_approval=False, allowed_region=None))
        self.mouse = MouseController(self.guard)

    @patch("src.tools.os_executor.pg.moveTo")
    def test_move(self, mock_move):
        self.mouse.move(100, 200)
        mock_move.assert_called_once()
        args = mock_move.call_args[0]
        self.assertEqual(args[:2], (100, 200))

    @patch("src.tools.os_executor.pg.click")
    def test_click(self, mock_click):
        self.mouse.click(50, 60, button="left", clicks=1)
        mock_click.assert_called_once()

    @patch("src.tools.os_executor.pg.click")
    def test_double_click(self, mock_click):
        self.mouse.double_click(10, 10)
        kwargs = mock_click.call_args[1]
        self.assertEqual(kwargs.get("clicks"), 2)

    @patch("src.tools.os_executor.pg.scroll")
    def test_scroll(self, mock_scroll):
        self.mouse.scroll(3)
        mock_scroll.assert_called_once()

    def test_move_outside_region_blocked(self):
        guard = SafetyGuard(SafetyConfig(require_approval=False, allowed_region=(0, 0, 100, 100)))
        mouse = MouseController(guard)
        with self.assertRaises(PermissionError):
            mouse.move(500, 500)


# ─────────────────────── KeyboardController ──────────────────────────────────

class TestKeyboardController(unittest.TestCase):
    def setUp(self):
        self.guard = SafetyGuard(SafetyConfig(require_approval=False))
        self.kb = KeyboardController(self.guard)

    @patch("src.tools.os_executor.pg.typewrite")
    def test_type_text(self, mock_type):
        self.kb.type_text("hello")
        mock_type.assert_called_once_with("hello", interval=0.02)

    @patch("src.tools.os_executor.pg.press")
    def test_press(self, mock_press):
        self.kb.press("enter")
        mock_press.assert_called_once_with("enter")

    @patch("src.tools.os_executor.pg.hotkey")
    def test_hotkey_allowed(self, mock_hk):
        self.kb.hotkey("ctrl", "c")
        mock_hk.assert_called_once_with("ctrl", "c")

    def test_hotkey_blocked(self):
        with self.assertRaises(PermissionError):
            self.kb.hotkey("alt", "f4")

    def test_type_too_long_blocked(self):
        guard = SafetyGuard(SafetyConfig(max_type_length=3))
        kb = KeyboardController(guard)
        with self.assertRaises(PermissionError):
            kb.type_text("toolong")


# ─────────────────────── OSAutomationTool ────────────────────────────────────

def _tool(require_approval: bool = False) -> OSAutomationTool:
    cfg = SafetyConfig(require_approval=require_approval)
    return OSAutomationTool(cfg)


class TestOSAutomationTool(unittest.TestCase):

    def test_implements_basetool(self):
        self.assertIsInstance(_tool(), BaseTool)

    def test_name(self):
        self.assertEqual(_tool().name, "os_automation")

    def test_args_schema_has_action(self):
        self.assertIn("action", _tool().args_schema["properties"])

    def test_unknown_action(self):
        result = _tool().execute(action="fly")
        self.assertFalse(result.success)
        self.assertIn("Unknown action", result.error)

    # ── screenshot ────────────────────────────────────────────────────────────
    @patch("src.tools.os_executor.pg.screenshot")
    def test_screenshot(self, mock_ss):
        import tempfile
        mock_ss.return_value = MagicMock(save=MagicMock())
        tmp = os.path.join(tempfile.mkdtemp(), "s.png")
        result = _tool().execute(action="screenshot", save_path=tmp)
        self.assertTrue(result.success)
        self.assertIn("path", result.data)

    # ── screen_size / mouse_pos ───────────────────────────────────────────────
    @patch("src.tools.os_executor.pg.size", return_value=(1920, 1080))
    def test_screen_size(self, _):
        result = _tool().execute(action="screen_size")
        self.assertTrue(result.success)
        self.assertEqual(result.data["width"], 1920)

    @patch("src.tools.os_executor.pg.position", return_value=(300, 400))
    def test_mouse_pos(self, _):
        result = _tool().execute(action="mouse_pos")
        self.assertTrue(result.success)
        self.assertEqual(result.data, {"x": 300, "y": 400})

    # ── move ─────────────────────────────────────────────────────────────────
    @patch("src.tools.os_executor.pg.moveTo")
    def test_move(self, mock_move):
        result = _tool().execute(action="move", x=100, y=200)
        self.assertTrue(result.success)
        self.assertEqual(result.data["moved_to"], (100, 200))

    def test_move_requires_approval_when_enabled(self):
        tool = _tool(require_approval=True)
        result = tool.execute(action="move", x=10, y=10)
        self.assertFalse(result.success)
        self.assertIn("requires human approval", result.error)

    def test_move_succeeds_after_approval(self):
        with patch("src.tools.os_executor.pg.moveTo"):
            tool = _tool(require_approval=True)
            key = "move_10_10"
            tool._safety.approve(key)
            result = tool.execute(action="move", x=10, y=10)
        self.assertTrue(result.success)

    # ── click ─────────────────────────────────────────────────────────────────
    @patch("src.tools.os_executor.pg.click")
    def test_click(self, mock_click):
        result = _tool().execute(action="click", x=50, y=60)
        self.assertTrue(result.success)

    # ── type ──────────────────────────────────────────────────────────────────
    @patch("src.tools.os_executor.pg.typewrite")
    def test_type(self, mock_type):
        result = _tool().execute(action="type", text="hello world")
        self.assertTrue(result.success)
        self.assertEqual(result.data["typed_length"], 11)

    def test_type_missing_text(self):
        result = _tool().execute(action="type")
        self.assertFalse(result.success)

    # ── press ─────────────────────────────────────────────────────────────────
    @patch("src.tools.os_executor.pg.press")
    def test_press(self, mock_press):
        result = _tool().execute(action="press", key="enter")
        self.assertTrue(result.success)
        self.assertEqual(result.data["pressed"], "enter")

    def test_press_missing_key(self):
        result = _tool().execute(action="press")
        self.assertFalse(result.success)

    # ── hotkey ────────────────────────────────────────────────────────────────
    @patch("src.tools.os_executor.pg.hotkey")
    def test_hotkey(self, mock_hk):
        result = _tool().execute(action="hotkey", keys=["ctrl", "c"])
        self.assertTrue(result.success)
        self.assertEqual(result.data["hotkey"], "ctrl+c")

    def test_hotkey_blocked_combination(self):
        result = _tool().execute(action="hotkey", keys=["alt", "f4"])
        self.assertFalse(result.success)
        self.assertIn("SafetyGuard", result.error)

    def test_hotkey_missing_keys(self):
        result = _tool().execute(action="hotkey")
        self.assertFalse(result.success)

    # ── open_app ──────────────────────────────────────────────────────────────
    @patch("subprocess.Popen")
    def test_open_app(self, mock_popen):
        result = _tool().execute(action="open_app", app_name="notepad")
        self.assertTrue(result.success)
        self.assertEqual(result.data["launched"], "notepad")

    def test_open_app_missing_name(self):
        result = _tool().execute(action="open_app")
        self.assertFalse(result.success)

    # ── open_url ──────────────────────────────────────────────────────────────
    @patch("webbrowser.open")
    def test_open_url(self, mock_wb):
        result = _tool().execute(action="open_url", url="https://example.com")
        self.assertTrue(result.success)

    def test_open_url_missing_url(self):
        result = _tool().execute(action="open_url")
        self.assertFalse(result.success)

    # ── open_file ─────────────────────────────────────────────────────────────
    def test_open_file_not_found(self):
        result = _tool().execute(action="open_file", file_path="/no/such/file.txt")
        self.assertFalse(result.success)
        self.assertIn("not found", result.error)

    # ── find_image ────────────────────────────────────────────────────────────
    @patch("src.tools.os_executor.pg.locateOnScreen", return_value=None)
    def test_find_image_not_found(self, _):
        result = _tool().execute(action="find_image", image_path="icon.png")
        self.assertTrue(result.success)
        self.assertFalse(result.data["found"])

    def test_find_image_missing_path(self):
        result = _tool().execute(action="find_image")
        self.assertFalse(result.success)

    # ── approve / pending ─────────────────────────────────────────────────────
    def test_approve(self):
        tool = _tool()
        result = tool.execute(action="approve", action_key="my_action")
        self.assertTrue(result.success)
        self.assertEqual(result.data["approved"], "my_action")

    def test_approve_missing_key(self):
        result = _tool().execute(action="approve")
        self.assertFalse(result.success)

    def test_pending(self):
        tool = _tool()
        tool._safety._pending_approvals["p1"] = False
        result = tool.execute(action="pending")
        self.assertTrue(result.success)
        self.assertIn("p1", result.data["pending_approvals"])

    # ── FailSafe ──────────────────────────────────────────────────────────────
    @patch("src.tools.os_executor.pg.moveTo", side_effect=pg.FailSafeException)
    def test_failsafe_returns_fail_result(self, _):
        import pyautogui as pg_mod
        result = _tool().execute(action="move", x=0, y=0)
        self.assertFalse(result.success)
        self.assertIn("FailSafe", result.error)


if __name__ == "__main__":
    unittest.main()

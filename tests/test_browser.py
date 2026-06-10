"""
tests/test_browser.py — Unit tests for WebBrowserTool using mocked Selenium.
No real Chrome instance is launched.
"""
import unittest
from unittest.mock import MagicMock, patch, PropertyMock

from src.tools.base import ToolResult
from src.tools.web_browser import (
    BrowserConfig,
    BrowserController,
    BrowserActions,
    PageExtractor,
    LocatorStrategy,
    WebBrowserTool,
)


def _mock_ctrl() -> BrowserController:
    """Returns a BrowserController with a fully mocked driver."""
    ctrl = BrowserController.__new__(BrowserController)
    ctrl.config = BrowserConfig()
    ctrl._driver = MagicMock()
    ctrl._driver.execute_script.return_value = "complete"
    return ctrl


# ─────────────────────── BrowserConfig tests ─────────────────────────────────

class TestBrowserConfig(unittest.TestCase):
    def test_defaults(self):
        cfg = BrowserConfig()
        self.assertTrue(cfg.headless)
        self.assertEqual(cfg.page_load_timeout, 30)
        self.assertEqual(cfg.explicit_wait, 10)

    def test_custom_values(self):
        cfg = BrowserConfig(headless=False, window_width=1920)
        self.assertFalse(cfg.headless)
        self.assertEqual(cfg.window_width, 1920)


# ─────────────────────── BrowserController tests ─────────────────────────────

class TestBrowserController(unittest.TestCase):

    def test_driver_raises_if_not_started(self):
        ctrl = BrowserController(BrowserConfig())
        with self.assertRaises(RuntimeError):
            _ = ctrl.driver

    def test_current_url(self):
        ctrl = _mock_ctrl()
        ctrl._driver.current_url = "https://example.com"
        self.assertEqual(ctrl.current_url(), "https://example.com")

    def test_page_title(self):
        ctrl = _mock_ctrl()
        ctrl._driver.title = "Example Domain"
        self.assertEqual(ctrl.page_title(), "Example Domain")

    def test_navigate_prepends_https(self):
        ctrl = _mock_ctrl()
        mock_wait = MagicMock()
        mock_wait.until.return_value = True
        with patch.object(ctrl, "_wait", return_value=mock_wait):
            ctrl.navigate("example.com")
        ctrl._driver.get.assert_called_once_with("https://example.com")

    def test_navigate_keeps_existing_scheme(self):
        ctrl = _mock_ctrl()
        mock_wait = MagicMock()
        mock_wait.until.return_value = True
        with patch.object(ctrl, "_wait", return_value=mock_wait):
            ctrl.navigate("http://example.com")
        ctrl._driver.get.assert_called_once_with("http://example.com")

    def test_screenshot_returns_path(self):
        import os, tempfile
        cfg = BrowserConfig(screenshot_dir=tempfile.mkdtemp())
        ctrl = BrowserController.__new__(BrowserController)
        ctrl.config = cfg
        ctrl._driver = MagicMock()
        ctrl._driver.save_screenshot.return_value = True
        path = ctrl.screenshot("test.png")
        self.assertTrue(path.endswith("test.png"))
        ctrl._driver.save_screenshot.assert_called_once()

    def test_quit_clears_driver(self):
        ctrl = _mock_ctrl()
        ctrl.quit()
        self.assertIsNone(ctrl._driver)

    def test_quit_idempotent(self):
        ctrl = BrowserController(BrowserConfig())
        ctrl.quit()   # should not raise even if never started

    def test_scroll_to_bottom(self):
        ctrl = _mock_ctrl()
        ctrl.scroll_to_bottom()
        ctrl._driver.execute_script.assert_called_with(
            "window.scrollTo(0, document.body.scrollHeight);"
        )


# ─────────────────────── PageExtractor tests ─────────────────────────────────

class TestPageExtractor(unittest.TestCase):

    def _make(self):
        ctrl = _mock_ctrl()
        return PageExtractor(ctrl), ctrl

    def test_get_text_returns_element_text(self):
        extractor, ctrl = self._make()
        mock_elem = MagicMock()
        mock_elem.text = "  Hello World  "
        with patch.object(ctrl, "find", return_value=mock_elem):
            result = extractor.get_text("h1")
        self.assertEqual(result, "Hello World")

    def test_get_all_texts(self):
        extractor, ctrl = self._make()
        elems = [MagicMock(text="A"), MagicMock(text="B"), MagicMock(text="")]
        with patch.object(ctrl, "find_all", return_value=elems):
            result = extractor.get_all_texts("p")
        self.assertEqual(result, ["A", "B"])

    def test_get_all_links(self):
        extractor, ctrl = self._make()
        a1 = MagicMock(text="Google")
        a1.get_attribute.return_value = "https://google.com"
        a2 = MagicMock(text="")
        a2.get_attribute.return_value = None
        with patch.object(ctrl, "find_all", return_value=[a1, a2]):
            links = extractor.get_all_links()
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["href"], "https://google.com")


# ─────────────────────── WebBrowserTool tests ─────────────────────────────────

class TestWebBrowserTool(unittest.TestCase):

    def _tool_with_mock_ctrl(self) -> WebBrowserTool:
        tool = WebBrowserTool(BrowserConfig())
        tool._ctrl     = _mock_ctrl()
        tool._actions  = BrowserActions(tool._ctrl)
        tool._extractor = PageExtractor(tool._ctrl)
        return tool

    # ── BaseTool interface ────────────────────────────────────────────────────
    def test_implements_basetool(self):
        from src.tools.base import BaseTool
        self.assertIsInstance(WebBrowserTool(), BaseTool)

    def test_name(self):
        self.assertEqual(WebBrowserTool().name, "web_browser")

    def test_args_schema_has_action(self):
        schema = WebBrowserTool().args_schema
        self.assertIn("action", schema["properties"])

    # ── action=close ─────────────────────────────────────────────────────────
    def test_close_before_start(self):
        tool = WebBrowserTool()
        result = tool.execute(action="close")
        self.assertTrue(result.success)

    def test_close_quits_driver(self):
        tool = self._tool_with_mock_ctrl()
        mock_driver = tool._ctrl._driver   # capture before close() nullifies _ctrl
        tool.execute(action="close")
        mock_driver.quit.assert_called()

    # ── action=open ──────────────────────────────────────────────────────────
    def test_open_missing_url(self):
        tool = self._tool_with_mock_ctrl()
        result = tool.execute(action="open")
        self.assertFalse(result.success)
        self.assertIn("url", result.error)

    def test_open_calls_navigate(self):
        tool = self._tool_with_mock_ctrl()
        tool._ctrl._driver.title = "Test"
        tool._ctrl._driver.current_url = "https://example.com"
        mock_wait = MagicMock()
        mock_wait.until.return_value = True
        with patch.object(tool._ctrl, "_wait", return_value=mock_wait):
            result = tool.execute(action="open", url="https://example.com")
        self.assertTrue(result.success)
        self.assertEqual(result.data["title"], "Test")

    # ── action=search ────────────────────────────────────────────────────────
    def test_search_missing_query(self):
        tool = self._tool_with_mock_ctrl()
        result = tool.execute(action="search")
        self.assertFalse(result.success)

    def test_search_delegates_to_actions(self):
        tool = self._tool_with_mock_ctrl()
        tool._actions.search_google = MagicMock(return_value=[{"title": "R1", "url": "u", "snippet": "s"}])
        result = tool.execute(action="search", query="python ai")
        self.assertTrue(result.success)
        self.assertEqual(len(result.data), 1)
        self.assertEqual(result.metadata["query"], "python ai")

    # ── action=click ─────────────────────────────────────────────────────────
    def test_click_missing_selector(self):
        tool = self._tool_with_mock_ctrl()
        result = tool.execute(action="click")
        self.assertFalse(result.success)

    def test_click_calls_ctrl(self):
        tool = self._tool_with_mock_ctrl()
        tool._ctrl.click = MagicMock()
        tool._ctrl._driver.current_url = "https://example.com"
        result = tool.execute(action="click", selector="#btn")
        self.assertTrue(result.success)
        tool._ctrl.click.assert_called_once_with("#btn", LocatorStrategy.CSS)

    # ── action=type ──────────────────────────────────────────────────────────
    def test_type_missing_args(self):
        tool = self._tool_with_mock_ctrl()
        result = tool.execute(action="type", selector="input")
        self.assertFalse(result.success)

    def test_type_calls_ctrl(self):
        tool = self._tool_with_mock_ctrl()
        tool._ctrl.type_text = MagicMock()
        result = tool.execute(action="type", selector="input#q", text="hello")
        self.assertTrue(result.success)
        tool._ctrl.type_text.assert_called_once()

    # ── action=extract ────────────────────────────────────────────────────────
    def test_extract_links(self):
        tool = self._tool_with_mock_ctrl()
        tool._extractor.get_all_links = MagicMock(return_value=[{"text": "Go", "href": "https://go.com"}])
        result = tool.execute(action="extract", target="links")
        self.assertTrue(result.success)
        self.assertEqual(result.data[0]["href"], "https://go.com")

    def test_extract_unknown_target(self):
        tool = self._tool_with_mock_ctrl()
        result = tool.execute(action="extract", target="bad_target")
        self.assertFalse(result.success)

    # ── action=screenshot ─────────────────────────────────────────────────────
    def test_screenshot(self):
        tool = self._tool_with_mock_ctrl()
        tool._ctrl.screenshot = MagicMock(return_value="/tmp/shot.png")
        result = tool.execute(action="screenshot")
        self.assertTrue(result.success)
        self.assertIn("path", result.data)

    # ── action=back ───────────────────────────────────────────────────────────
    def test_back(self):
        tool = self._tool_with_mock_ctrl()
        tool._ctrl.go_back = MagicMock()
        tool._ctrl._driver.current_url = "https://prev.com"
        result = tool.execute(action="back")
        self.assertTrue(result.success)
        tool._ctrl.go_back.assert_called_once()

    # ── unknown action ─────────────────────────────────────────────────────────
    def test_unknown_action(self):
        tool = self._tool_with_mock_ctrl()
        result = tool.execute(action="fly_to_moon")
        self.assertFalse(result.success)


if __name__ == "__main__":
    unittest.main()

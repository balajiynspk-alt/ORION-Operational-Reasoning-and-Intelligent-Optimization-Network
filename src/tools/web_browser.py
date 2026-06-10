"""
src/tools/web_browser.py — Selenium Browser Agent
Modular architecture:
  BrowserConfig → BrowserController → ElementLocator → PageExtractor → WebBrowserTool
"""

import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from selenium import webdriver
from selenium.common.exceptions import (
    ElementClickInterceptedException,
    ElementNotInteractableException,
    NoSuchElementException,
    StaleElementReferenceException,
    TimeoutException,
    WebDriverException,
)
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.chrome.service import Service as ChromeService
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.remote.webdriver import WebDriver
from selenium.webdriver.remote.webelement import WebElement
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait
from webdriver_manager.chrome import ChromeDriverManager

from src.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


# ─────────────────────────── Enums & Config ──────────────────────────────────

class LocatorStrategy(str, Enum):
    CSS       = "css"
    XPATH     = "xpath"
    ID        = "id"
    NAME      = "name"
    TEXT      = "text"       # find by visible text (link / button)
    PARTIAL   = "partial"    # partial link text


@dataclass
class BrowserConfig:
    """All knobs for the Chrome driver."""
    headless: bool         = True
    profile_dir: str       = "data/browser_profile"
    screenshot_dir: str    = "data/screenshots"
    page_load_timeout: int = 30       # seconds
    implicit_wait: int     = 5        # seconds
    explicit_wait: int     = 10       # seconds
    window_width: int      = 1280
    window_height: int     = 900
    disable_images: bool   = False    # speeds up scraping when True
    extra_args: List[str]  = field(default_factory=list)


# ─────────────────────────── Browser Controller ──────────────────────────────

class BrowserController:
    """
    Manages the Chrome WebDriver lifecycle and exposes
    low-level primitives: navigate, find, click, type, scroll, screenshot.
    """

    def __init__(self, config: BrowserConfig):
        self.config = config
        self._driver: Optional[WebDriver] = None
        os.makedirs(config.profile_dir,   exist_ok=True)
        os.makedirs(config.screenshot_dir, exist_ok=True)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Launches Chrome. Idempotent — does nothing if already running."""
        if self._driver:
            return
        opts = ChromeOptions()
        if self.config.headless:
            opts.add_argument("--headless=new")
        opts.add_argument("--no-sandbox")
        opts.add_argument("--disable-dev-shm-usage")
        opts.add_argument("--disable-gpu")
        opts.add_argument(f"--window-size={self.config.window_width},{self.config.window_height}")
        opts.add_argument(f"--user-data-dir={os.path.abspath(self.config.profile_dir)}")
        if self.config.disable_images:
            prefs = {"profile.managed_default_content_settings.images": 2}
            opts.add_experimental_option("prefs", prefs)
        for arg in self.config.extra_args:
            opts.add_argument(arg)

        service = ChromeService(ChromeDriverManager().install())
        self._driver = webdriver.Chrome(service=service, options=opts)
        self._driver.set_page_load_timeout(self.config.page_load_timeout)
        self._driver.implicitly_wait(self.config.implicit_wait)
        logger.info("Chrome started (headless=%s).", self.config.headless)

    def quit(self) -> None:
        """Closes the browser and releases resources."""
        if self._driver:
            self._driver.quit()
            self._driver = None
            logger.info("Chrome closed.")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.quit()

    @property
    def driver(self) -> WebDriver:
        if not self._driver:
            raise RuntimeError("Browser not started. Call start() first.")
        return self._driver

    def _wait(self, timeout: Optional[int] = None) -> WebDriverWait:
        return WebDriverWait(self.driver, timeout or self.config.explicit_wait)

    # ── Navigation ────────────────────────────────────────────────────────────

    def navigate(self, url: str) -> None:
        """Navigates to *url* and waits for document.readyState == 'complete'."""
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        self.driver.get(url)
        self._wait().until(
            lambda d: d.execute_script("return document.readyState") == "complete"
        )
        logger.debug("Navigated to %s", url)

    def current_url(self) -> str:
        return self.driver.current_url

    def page_title(self) -> str:
        return self.driver.title

    def page_source(self) -> str:
        return self.driver.page_source

    def go_back(self) -> None:
        self.driver.back()

    def refresh(self) -> None:
        self.driver.refresh()

    def scroll_to_bottom(self) -> None:
        self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")

    def scroll_to_element(self, element: WebElement) -> None:
        self.driver.execute_script("arguments[0].scrollIntoView({block:'center'});", element)

    # ── Element Finding ───────────────────────────────────────────────────────

    def _by(self, strategy: LocatorStrategy):
        return {
            LocatorStrategy.CSS:     By.CSS_SELECTOR,
            LocatorStrategy.XPATH:   By.XPATH,
            LocatorStrategy.ID:      By.ID,
            LocatorStrategy.NAME:    By.NAME,
            LocatorStrategy.TEXT:    By.LINK_TEXT,
            LocatorStrategy.PARTIAL: By.PARTIAL_LINK_TEXT,
        }[strategy]

    def find(
        self,
        selector: str,
        strategy: LocatorStrategy = LocatorStrategy.CSS,
        timeout: Optional[int] = None,
    ) -> WebElement:
        """Waits until element is present and returns it."""
        by = self._by(strategy)
        return self._wait(timeout).until(EC.presence_of_element_located((by, selector)))

    def find_all(
        self,
        selector: str,
        strategy: LocatorStrategy = LocatorStrategy.CSS,
    ) -> List[WebElement]:
        """Returns all matching elements (empty list if none found)."""
        try:
            by = self._by(strategy)
            return self.driver.find_elements(by, selector)
        except WebDriverException:
            return []

    def find_clickable(
        self,
        selector: str,
        strategy: LocatorStrategy = LocatorStrategy.CSS,
        timeout: Optional[int] = None,
    ) -> WebElement:
        """Waits until element is clickable and returns it."""
        by = self._by(strategy)
        return self._wait(timeout).until(EC.element_to_be_clickable((by, selector)))

    # ── Interaction ───────────────────────────────────────────────────────────

    def click(
        self,
        selector: str,
        strategy: LocatorStrategy = LocatorStrategy.CSS,
        js_fallback: bool = True,
    ) -> None:
        """
        Clicks an element. Falls back to JS click if intercepted.
        """
        element = self.find_clickable(selector, strategy)
        self.scroll_to_element(element)
        try:
            element.click()
        except ElementClickInterceptedException:
            if js_fallback:
                logger.debug("Regular click intercepted, using JS click.")
                self.driver.execute_script("arguments[0].click();", element)
            else:
                raise

    def type_text(
        self,
        selector: str,
        text: str,
        strategy: LocatorStrategy = LocatorStrategy.CSS,
        clear_first: bool = True,
        press_enter: bool = False,
    ) -> None:
        """Types *text* into a form field."""
        element = self.find(selector, strategy)
        self.scroll_to_element(element)
        if clear_first:
            element.clear()
        element.send_keys(text)
        if press_enter:
            element.send_keys(Keys.RETURN)

    def select_option(
        self,
        selector: str,
        value: str = None,
        text: str = None,
        index: int = None,
        strategy: LocatorStrategy = LocatorStrategy.CSS,
    ) -> None:
        """Selects an <option> by value, visible text, or index."""
        element = self.find(selector, strategy)
        sel = Select(element)
        if value is not None:
            sel.select_by_value(value)
        elif text is not None:
            sel.select_by_visible_text(text)
        elif index is not None:
            sel.select_by_index(index)

    def hover(self, selector: str, strategy: LocatorStrategy = LocatorStrategy.CSS) -> None:
        from selenium.webdriver.common.action_chains import ActionChains
        element = self.find(selector, strategy)
        ActionChains(self.driver).move_to_element(element).perform()

    # ── Screenshot ────────────────────────────────────────────────────────────

    def screenshot(self, filename: str = None) -> str:
        """Saves a PNG screenshot. Returns the absolute path."""
        if not filename:
            filename = f"screenshot_{int(time.time())}.png"
        path = os.path.join(self.config.screenshot_dir, filename)
        self.driver.save_screenshot(path)
        logger.info("Screenshot saved: %s", path)
        return os.path.abspath(path)

    # ── Wait helpers ──────────────────────────────────────────────────────────

    def wait_for_url_contains(self, fragment: str, timeout: int = 10) -> bool:
        try:
            return self._wait(timeout).until(EC.url_contains(fragment))
        except TimeoutException:
            return False

    def wait_for_text_in_element(self, selector: str, text: str, timeout: int = 10) -> bool:
        try:
            by = self._by(LocatorStrategy.CSS)
            return self._wait(timeout).until(EC.text_to_be_present_in_element((by, selector), text))
        except TimeoutException:
            return False


# ─────────────────────────── Page Extractor ──────────────────────────────────

class PageExtractor:
    """Extracts structured data from the current browser page."""

    def __init__(self, controller: BrowserController):
        self._ctrl = controller

    def get_text(self, selector: str, strategy: LocatorStrategy = LocatorStrategy.CSS) -> str:
        try:
            return self._ctrl.find(selector, strategy).text.strip()
        except (NoSuchElementException, TimeoutException):
            return ""

    def get_all_texts(self, selector: str, strategy: LocatorStrategy = LocatorStrategy.CSS) -> List[str]:
        return [el.text.strip() for el in self._ctrl.find_all(selector, strategy) if el.text.strip()]

    def get_attribute(self, selector: str, attr: str, strategy: LocatorStrategy = LocatorStrategy.CSS) -> str:
        try:
            return self._ctrl.find(selector, strategy).get_attribute(attr) or ""
        except (NoSuchElementException, TimeoutException):
            return ""

    def get_all_links(self) -> List[Dict[str, str]]:
        """Returns all anchor tags as [{'text': '...', 'href': '...'}]."""
        anchors = self._ctrl.find_all("a[href]")
        return [
            {"text": a.text.strip(), "href": a.get_attribute("href") or ""}
            for a in anchors
            if a.get_attribute("href")
        ]

    def extract_table(self, selector: str = "table") -> List[Dict[str, str]]:
        """Extracts the first matching <table> as a list of row-dicts."""
        try:
            table = self._ctrl.find(selector)
        except (NoSuchElementException, TimeoutException):
            return []

        headers: List[str] = []
        rows: List[Dict[str, str]] = []

        header_cells = table.find_elements(By.CSS_SELECTOR, "thead th, thead td")
        if header_cells:
            headers = [c.text.strip() for c in header_cells]

        for tr in table.find_elements(By.CSS_SELECTOR, "tbody tr, tr"):
            cells = [td.text.strip() for td in tr.find_elements(By.CSS_SELECTOR, "td, th")]
            if not cells:
                continue
            if not headers:
                headers = [f"col_{i}" for i in range(len(cells))]
            rows.append(dict(zip(headers, cells)))

        return rows

    def extract_all_tables(self) -> List[List[Dict[str, str]]]:
        tables = self._ctrl.find_all("table")
        result = []
        for t in tables:
            headers: List[str] = []
            rows: List[Dict[str, str]] = []
            ths = t.find_elements(By.CSS_SELECTOR, "thead th")
            if ths:
                headers = [th.text.strip() for th in ths]
            for tr in t.find_elements(By.CSS_SELECTOR, "tbody tr"):
                cells = [td.text.strip() for td in tr.find_elements(By.TAG_NAME, "td")]
                if cells:
                    if not headers:
                        headers = [f"col_{i}" for i in range(len(cells))]
                    rows.append(dict(zip(headers, cells)))
            if rows:
                result.append(rows)
        return result


# ─────────────────────────── High-Level Actions ──────────────────────────────

class BrowserActions:
    """
    Composes BrowserController + PageExtractor into high-level task methods:
    search_google, fill_form, submit_form, login.
    """

    GOOGLE_SEARCH_BOX = 'textarea[name="q"], input[name="q"]'
    GOOGLE_RESULTS    = "div.g"
    GOOGLE_RESULT_LINK = "a"
    GOOGLE_RESULT_TITLE = "h3"

    def __init__(self, controller: BrowserController):
        self._ctrl = controller
        self._extractor = PageExtractor(controller)

    def search_google(self, query: str) -> List[Dict[str, str]]:
        """
        Navigates to Google, types *query*, and returns the top results.
        Each result: {'title': '...', 'url': '...', 'snippet': '...'}.
        """
        self._ctrl.navigate("https://www.google.com")
        # Accept cookie consent if present (EU)
        try:
            self._ctrl.click('button[id="L2AGLb"], button[aria-label*="Accept"]')
        except Exception:
            pass

        self._ctrl.type_text(self.GOOGLE_SEARCH_BOX, query, press_enter=True)
        self._ctrl.wait_for_url_contains("search?q=", timeout=8)
        time.sleep(1)   # let JS paint results

        results: List[Dict[str, str]] = []
        for card in self._ctrl.find_all(self.GOOGLE_RESULTS)[:10]:
            try:
                title = card.find_element(By.CSS_SELECTOR, self.GOOGLE_RESULT_TITLE).text.strip()
                url   = card.find_element(By.CSS_SELECTOR, self.GOOGLE_RESULT_LINK).get_attribute("href") or ""
                # Snippet is in the first <span> inside the description div
                try:
                    snippet = card.find_element(By.CSS_SELECTOR, "div[data-sncf] span, div.VwiC3b span").text.strip()
                except NoSuchElementException:
                    snippet = ""
                if title and url:
                    results.append({"title": title, "url": url, "snippet": snippet})
            except (NoSuchElementException, StaleElementReferenceException):
                continue
        return results

    def fill_form(self, field_map: Dict[str, str]) -> None:
        """
        Fills multiple form fields.
        field_map: {css_selector: value_to_type}
        """
        for selector, value in field_map.items():
            try:
                # Try text input first
                element = self._ctrl.find(selector)
                tag = element.tag_name.lower()
                input_type = (element.get_attribute("type") or "").lower()

                if tag == "select":
                    Select(element).select_by_visible_text(value)
                elif input_type == "checkbox":
                    should_check = value.lower() in ("true", "1", "yes", "on")
                    if element.is_selected() != should_check:
                        element.click()
                elif input_type == "radio":
                    if not element.is_selected():
                        element.click()
                else:
                    element.clear()
                    element.send_keys(value)
            except Exception as exc:
                logger.warning("fill_form: could not fill '%s': %s", selector, exc)

    def submit_form(self, submit_selector: str = 'button[type="submit"], input[type="submit"]') -> None:
        """Clicks the form submit button."""
        self._ctrl.click(submit_selector)

    def login(self, url: str, username_selector: str, password_selector: str,
              username: str, password: str, submit_selector: str) -> None:
        """Generic login flow."""
        self._ctrl.navigate(url)
        self.fill_form({username_selector: username, password_selector: password})
        self.submit_form(submit_selector)


# ─────────────────────────── WebBrowserTool (BaseTool) ───────────────────────

class WebBrowserTool(BaseTool):
    """
    Agent-callable Selenium tool that wraps BrowserController + BrowserActions.

    Supported actions (passed as action= kwarg):
      open        — open a URL and return title + current URL
      search      — Google search, returns top results list
      click       — click a CSS/XPath selector
      type        — type text into a selector
      select      — pick a <select> option
      extract     — extract text / links / table from the page
      screenshot  — save PNG and return path
      back        — navigate back
      close       — quit the browser
    """

    def __init__(self, config: BrowserConfig = None):
        self._config = config or BrowserConfig()
        self._ctrl: Optional[BrowserController] = None
        self._actions: Optional[BrowserActions] = None
        self._extractor: Optional[PageExtractor] = None

    # ── BaseTool interface ────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "web_browser"

    @property
    def description(self) -> str:
        return (
            "Controls a real Chrome browser session. Can open URLs, search Google, "
            "click elements, fill and submit forms, extract page data, and take screenshots. "
            "Use this for JavaScript-rendered pages or sites requiring login — "
            "use web_scraper for simple static HTML pages."
        )

    @property
    def args_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action":   {"type": "string", "enum": ["open","search","click","type","select","extract","screenshot","back","close"]},
                "url":      {"type": "string"},
                "query":    {"type": "string"},
                "selector": {"type": "string"},
                "strategy": {"type": "string", "enum": ["css","xpath","id","name","text","partial"], "default": "css"},
                "text":     {"type": "string"},
                "value":    {"type": "string"},
                "target":   {"type": "string", "enum": ["text","links","table","all_tables","source"], "default": "text"},
                "fields":   {"type": "object"},
                "filename": {"type": "string"},
            },
        }

    # ── Lifecycle helpers ─────────────────────────────────────────────────────

    def _ensure_started(self) -> None:
        if not self._ctrl:
            self._ctrl = BrowserController(self._config)
            self._ctrl.start()
            self._actions   = BrowserActions(self._ctrl)
            self._extractor = PageExtractor(self._ctrl)

    def close(self) -> None:
        if self._ctrl:
            self._ctrl.quit()
            self._ctrl     = None
            self._actions  = None
            self._extractor = None

    # ── Main dispatch ─────────────────────────────────────────────────────────

    def execute(self, action: str, **kwargs) -> ToolResult:
        try:
            if action == "close":
                self.close()
                return ToolResult.ok("Browser closed.")

            self._ensure_started()

            dispatch = {
                "open":       self._open,
                "search":     self._search,
                "click":      self._click,
                "type":       self._type,
                "select":     self._select,
                "extract":    self._extract,
                "screenshot": self._screenshot,
                "back":       self._back,
            }
            handler = dispatch.get(action)
            if not handler:
                return ToolResult.fail(f"Unknown action '{action}'.")
            return handler(**kwargs)

        except TimeoutException as exc:
            return ToolResult.fail(f"Timeout waiting for element: {exc}", metadata={"action": action})
        except WebDriverException as exc:
            return ToolResult.fail(f"WebDriver error: {exc.msg}", metadata={"action": action})
        except Exception as exc:
            logger.exception("Unexpected error in WebBrowserTool.execute")
            return ToolResult.fail(str(exc), metadata={"action": action})

    # ── Action handlers ───────────────────────────────────────────────────────

    def _open(self, url: str = "", **_) -> ToolResult:
        if not url:
            return ToolResult.fail("'url' is required for action=open.")
        self._ctrl.navigate(url)
        return ToolResult.ok(
            {"title": self._ctrl.page_title(), "url": self._ctrl.current_url()},
            metadata={"action": "open", "url": url},
        )

    def _search(self, query: str = "", **_) -> ToolResult:
        if not query:
            return ToolResult.fail("'query' is required for action=search.")
        results = self._actions.search_google(query)
        return ToolResult.ok(
            results,
            metadata={"action": "search", "query": query, "result_count": len(results)},
        )

    def _click(self, selector: str = "", strategy: str = "css", **_) -> ToolResult:
        if not selector:
            return ToolResult.fail("'selector' is required for action=click.")
        strat = LocatorStrategy(strategy)
        self._ctrl.click(selector, strat)
        return ToolResult.ok(
            {"clicked": selector, "url": self._ctrl.current_url()},
            metadata={"action": "click", "selector": selector},
        )

    def _type(self, selector: str = "", text: str = "", strategy: str = "css",
               press_enter: bool = False, **_) -> ToolResult:
        if not selector or not text:
            return ToolResult.fail("'selector' and 'text' are required for action=type.")
        self._ctrl.type_text(selector, text, LocatorStrategy(strategy), press_enter=press_enter)
        return ToolResult.ok(
            {"typed": text, "into": selector},
            metadata={"action": "type"},
        )

    def _select(self, selector: str = "", value: str = None, text: str = None,
                index: int = None, strategy: str = "css", **_) -> ToolResult:
        if not selector:
            return ToolResult.fail("'selector' is required for action=select.")
        self._ctrl.select_option(selector, value=value, text=text, index=index,
                                  strategy=LocatorStrategy(strategy))
        return ToolResult.ok({"selected": value or text or index}, metadata={"action": "select"})

    def _extract(self, target: str = "text", selector: str = "", strategy: str = "css", **_) -> ToolResult:
        strat = LocatorStrategy(strategy)
        if target == "text":
            if selector:
                data = self._extractor.get_text(selector, strat)
            else:
                data = self._ctrl.driver.find_element(By.TAG_NAME, "body").text.strip()
        elif target == "links":
            data = self._extractor.get_all_links()
        elif target == "table":
            data = self._extractor.extract_table(selector or "table")
        elif target == "all_tables":
            data = self._extractor.extract_all_tables()
        elif target == "source":
            data = self._ctrl.page_source()
        else:
            return ToolResult.fail(f"Unknown extract target '{target}'.")

        return ToolResult.ok(
            data,
            metadata={"action": "extract", "target": target, "url": self._ctrl.current_url()},
        )

    def _screenshot(self, filename: str = None, **_) -> ToolResult:
        path = self._ctrl.screenshot(filename)
        return ToolResult.ok({"path": path}, metadata={"action": "screenshot"})

    def _back(self, **_) -> ToolResult:
        self._ctrl.go_back()
        return ToolResult.ok({"url": self._ctrl.current_url()}, metadata={"action": "back"})

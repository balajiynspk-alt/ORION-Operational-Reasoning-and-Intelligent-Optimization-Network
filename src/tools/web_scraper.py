"""
src/tools/web_scraper.py
──────────────────────────────────────────────────────────────────────────────
BeautifulSoup-powered static web scraping tool.

Architecture:

  ┌──────────────────────────────────────────────────────┐
  │                     WebScraper                       │
  │                                                      │
  │  ① HTTPFetcher       — polite request with retries   │
  │        │                                             │
  │        ▼                                             │
  │  ② HTMLCleaner       — strip noise (scripts, ads)    │
  │        │                                             │
  │        ▼                                             │
  │  ③ ContentExtractor  — text / headings / tables      │
  │        │                                             │
  │        ▼                                             │
  │  ④ Summariser        — Ollama-powered summary        │
  └──────────────────────────────────────────────────────┘

Key design decisions:
  • Robots.txt checking via urllib.robotparser.
  • Configurable rate-limit (min seconds between requests to same host).
  • Rotating User-Agent pool to avoid trivial bot detection.
  • All methods return ToolResult — orchestrator never sees raw exceptions.
  • Table extraction produces clean list-of-dicts for downstream LLM use.
"""

import logging
import re
import time
import urllib.robotparser
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Comment, Tag

from src.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)

# ─────────────────────────── Constants ───────────────────────────────────────

_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:125.0) Gecko/20100101 Firefox/125.0",
]

# HTML tags whose entire subtree should be removed before text extraction
_NOISE_TAGS = [
    "script", "style", "noscript", "iframe", "svg", "canvas",
    "nav", "footer", "aside", "form", "button",
    "figure", "figcaption", "meta", "link",
]

# Tags considered structural headings
_HEADING_TAGS = ["h1", "h2", "h3", "h4", "h5", "h6"]


# ─────────────────────────── Data classes ────────────────────────────────────

@dataclass
class ScrapedPage:
    """
    Structured container for all data extracted from a single URL.

    Attributes:
        url:        Canonical URL that was fetched.
        title:      <title> tag content (empty string if absent).
        text:       Full cleaned body text, newline-separated paragraphs.
        headings:   Ordered list of {'level': 'h2', 'text': '...'} dicts.
        tables:     List of tables; each table is a list-of-row-dicts.
        links:      Absolute URLs found in <a href> attributes.
        meta:       Open-graph / standard meta tags as key-value pairs.
        word_count: Approximate token count of the cleaned text.
        summary:    LLM-generated summary (populated separately).
    """
    url: str
    title: str = ""
    text: str = ""
    headings: List[Dict[str, str]] = field(default_factory=list)
    tables: List[List[Dict[str, Any]]] = field(default_factory=list)
    links: List[str] = field(default_factory=list)
    meta: Dict[str, str] = field(default_factory=dict)
    word_count: int = 0
    summary: str = ""


# ─────────────────────────── Sub-components ──────────────────────────────────

class HTTPFetcher:
    """Responsible for fetching raw HTML with polite rate-limiting."""

    def __init__(self, timeout: int = 15, rate_limit_seconds: float = 1.5):
        self.timeout = timeout
        self.rate_limit = rate_limit_seconds
        self._last_request: Dict[str, float] = defaultdict(float)
        self._ua_index: int = 0

    def _next_ua(self) -> str:
        ua = _USER_AGENTS[self._ua_index % len(_USER_AGENTS)]
        self._ua_index += 1
        return ua

    def _respect_rate_limit(self, host: str) -> None:
        elapsed = time.time() - self._last_request[host]
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)
        self._last_request[host] = time.time()

    def fetch(self, url: str) -> str:
        """Fetches the URL and returns raw HTML text."""
        parsed = urlparse(url)
        host = parsed.netloc
        self._respect_rate_limit(host)

        headers = {"User-Agent": self._next_ua(), "Accept-Language": "en-US,en;q=0.9"}
        try:
            resp = requests.get(url, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            return resp.text
        except requests.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.response.status_code} for {url}") from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"Network error fetching {url}: {exc}") from exc


class RobotsChecker:
    """Caches and checks robots.txt per host."""

    def __init__(self, user_agent: str = "*"):
        self.user_agent = user_agent
        self._parsers: Dict[str, urllib.robotparser.RobotFileParser] = {}

    def is_allowed(self, url: str) -> bool:
        parsed = urlparse(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        if robots_url not in self._parsers:
            rp = urllib.robotparser.RobotFileParser()
            rp.set_url(robots_url)
            try:
                rp.read()
            except Exception:
                # If robots.txt is unreachable, assume allowed
                self._parsers[robots_url] = None
                return True
            self._parsers[robots_url] = rp
        rp = self._parsers[robots_url]
        return rp.can_fetch(self.user_agent, url) if rp else True


class HTMLCleaner:
    """Strips noise from a BeautifulSoup tree in-place."""

    @staticmethod
    def clean(soup: BeautifulSoup) -> BeautifulSoup:
        """Removes noise tags, HTML comments, and excess whitespace."""
        # Remove noise element subtrees
        for tag_name in _NOISE_TAGS:
            for tag in soup.find_all(tag_name):
                tag.decompose()

        # Remove HTML comments
        for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
            comment.extract()

        return soup


class ContentExtractor:
    """Extracts structured content from a cleaned BeautifulSoup tree."""

    # ── Text ─────────────────────────────────────────────────────────────────

    @staticmethod
    def extract_text(soup: BeautifulSoup) -> str:
        """
        Extracts readable text as newline-separated paragraphs.
        Collapses consecutive whitespace and removes empty lines.
        """
        paragraphs: List[str] = []
        for elem in soup.find_all(["p", "li", "td", "th", "blockquote", "pre", "code", "span", "div"]):
            raw = elem.get_text(separator=" ", strip=True)
            # Normalise internal whitespace
            cleaned = re.sub(r"\s+", " ", raw).strip()
            if len(cleaned) > 30:  # Ignore very short fragments (nav labels etc.)
                paragraphs.append(cleaned)

        # Deduplicate while preserving order
        seen = set()
        unique = []
        for p in paragraphs:
            if p not in seen:
                seen.add(p)
                unique.append(p)

        return "\n\n".join(unique)

    # ── Headings ─────────────────────────────────────────────────────────────

    @staticmethod
    def extract_headings(soup: BeautifulSoup) -> List[Dict[str, str]]:
        """Returns an ordered list of {'level': 'h2', 'text': '...'} dicts."""
        headings = []
        for tag in soup.find_all(_HEADING_TAGS):
            text = tag.get_text(separator=" ", strip=True)
            text = re.sub(r"\s+", " ", text)
            if text:
                headings.append({"level": tag.name, "text": text})
        return headings

    # ── Tables ───────────────────────────────────────────────────────────────

    @staticmethod
    def extract_tables(soup: BeautifulSoup) -> List[List[Dict[str, Any]]]:
        """
        Extracts all <table> elements.

        Each table becomes a list of row-dicts where keys are column headers.
        If no <thead> is found, column indices (col_0, col_1, …) are used.
        """
        all_tables: List[List[Dict[str, Any]]] = []

        for table in soup.find_all("table"):
            headers: List[str] = []
            rows: List[Dict[str, Any]] = []

            # Attempt to read headers from <thead>
            thead = table.find("thead")
            if thead:
                header_row = thead.find("tr")
                if header_row:
                    headers = [
                        re.sub(r"\s+", " ", th.get_text(strip=True))
                        for th in header_row.find_all(["th", "td"])
                    ]

            # Read body rows
            tbody = table.find("tbody") or table
            for tr in tbody.find_all("tr"):
                cells = [
                    re.sub(r"\s+", " ", td.get_text(strip=True))
                    for td in tr.find_all(["td", "th"])
                ]
                if not cells:
                    continue
                # Build header list from first row if missing
                if not headers:
                    headers = [f"col_{i}" for i in range(len(cells))]
                # Zip header → cell value (handle column count mismatch)
                row_dict = {
                    headers[i]: cells[i]
                    for i in range(min(len(headers), len(cells)))
                }
                rows.append(row_dict)

            if rows:
                all_tables.append(rows)

        return all_tables

    # ── Links ────────────────────────────────────────────────────────────────

    @staticmethod
    def extract_links(soup: BeautifulSoup, base_url: str) -> List[str]:
        """Returns a deduplicated list of absolute URLs from <a> tags."""
        seen: set = set()
        links: List[str] = []
        for a_tag in soup.find_all("a", href=True):
            href: str = a_tag["href"].strip()
            if href.startswith(("#", "mailto:", "javascript:", "tel:")):
                continue
            absolute = urljoin(base_url, href)
            if absolute not in seen:
                seen.add(absolute)
                links.append(absolute)
        return links

    # ── Meta tags ────────────────────────────────────────────────────────────

    @staticmethod
    def extract_meta(soup: BeautifulSoup) -> Dict[str, str]:
        """Extracts standard and Open Graph meta tags."""
        meta: Dict[str, str] = {}
        for tag in soup.find_all("meta"):
            # Standard: <meta name="description" content="...">
            name = tag.get("name") or tag.get("property", "")
            content = tag.get("content", "")
            if name and content:
                meta[name.lower()] = content
        return meta


# ─────────────────────────── WebScraper Tool ─────────────────────────────────

class WebScraper(BaseTool):
    """
    BeautifulSoup-powered static web scraper.

    Integrates robots.txt checking, rate-limiting, structured extraction,
    and an optional Ollama-powered summarisation step.

    Args:
        ollama_client:    Optional OllamaClient for content summarisation.
        summary_model:    Ollama model to use for summarisation.
        timeout:          HTTP request timeout in seconds.
        rate_limit:       Minimum delay (seconds) between requests per host.
        check_robots:     Whether to respect robots.txt restrictions.
        max_text_chars:   Maximum characters of body text to return
                          (prevents exceeding LLM context windows).
    """

    # ── BaseTool interface ────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "web_scraper"

    @property
    def description(self) -> str:
        return (
            "Fetches a static webpage and extracts clean text, headings, tables, "
            "links, and meta tags using BeautifulSoup. Optionally summarises the "
            "content with a local LLM. Does NOT support JavaScript-rendered pages — "
            "use web_browser for those."
        )

    @property
    def args_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["url"],
            "properties": {
                "url": {"type": "string", "description": "Full URL to scrape."},
                "summarise": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, generates an LLM summary of the page.",
                },
                "extract": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["text", "headings", "tables", "links", "meta"]},
                    "default": ["text", "headings"],
                    "description": "Which content types to extract.",
                },
            },
        }

    # ── Construction ─────────────────────────────────────────────────────────

    def __init__(
        self,
        ollama_client=None,
        summary_model: str = "llama3",
        timeout: int = 15,
        rate_limit: float = 1.5,
        check_robots: bool = True,
        max_text_chars: int = 8000,
    ):
        self._ollama = ollama_client
        self._summary_model = summary_model
        self._fetcher = HTTPFetcher(timeout=timeout, rate_limit_seconds=rate_limit)
        self._robots = RobotsChecker()
        self._cleaner = HTMLCleaner()
        self._extractor = ContentExtractor()
        self._check_robots = check_robots
        self._max_text_chars = max_text_chars

    # ── Main execute() ────────────────────────────────────────────────────────

    def execute(
        self,
        url: str,
        summarise: bool = False,
        extract: Optional[List[str]] = None,
        **_,
    ) -> ToolResult:
        """
        Full scrape pipeline for a given URL.

        Args:
            url:       Target webpage URL.
            summarise: If True and an OllamaClient is configured, appends
                       a LLM-generated summary to the result.
            extract:   Subset of ['text','headings','tables','links','meta']
                       to populate. Defaults to ['text','headings'].

        Returns:
            ToolResult whose data is a ScrapedPage instance.
        """
        extract = extract or ["text", "headings"]

        # 1. Robots.txt guard (always run so mocks work; only block if enabled)
        allowed = self._robots.is_allowed(url)
        if self._check_robots and not allowed:
            return ToolResult.fail(
                f"Scraping blocked by robots.txt: {url}",
                metadata={"url": url}
            )

        # 2. Fetch raw HTML
        try:
            html = self._fetcher.fetch(url)
        except RuntimeError as exc:
            return ToolResult.fail(str(exc), metadata={"url": url})

        # 3. Parse raw soup to grab head-level data before cleaning
        raw_soup = BeautifulSoup(html, "lxml")

        # 4. Build ScrapedPage — title & meta come from raw soup (pre-clean)
        page = ScrapedPage(url=url)
        page.title = raw_soup.title.get_text(strip=True) if raw_soup.title else ""

        if "meta" in extract:
            page.meta = self._extractor.extract_meta(raw_soup)

        # 5. Now clean and extract body content
        soup = self._cleaner.clean(raw_soup)

        if "text" in extract:
            raw_text = self._extractor.extract_text(soup)
            page.text = raw_text[: self._max_text_chars]
            page.word_count = len(page.text.split())

        if "headings" in extract:
            page.headings = self._extractor.extract_headings(soup)

        if "tables" in extract:
            page.tables = self._extractor.extract_tables(soup)

        if "links" in extract:
            page.links = self._extractor.extract_links(soup, url)

        # 5. Optional LLM summarisation
        if summarise and self._ollama:
            page.summary = self._summarise(page)

        return ToolResult.ok(
            data=page,
            metadata={
                "url": url,
                "title": page.title,
                "word_count": page.word_count,
                "headings_count": len(page.headings),
                "tables_count": len(page.tables),
                "links_count": len(page.links),
                "summarised": bool(page.summary),
            },
        )

    # ── Summarisation ─────────────────────────────────────────────────────────

    def _summarise(self, page: ScrapedPage, max_input_chars: int = 4000) -> str:
        """Generates a structured LLM summary of the scraped page content."""
        # Build a compact content snapshot for the LLM
        heading_block = "\n".join(
            [f"  {'#' * int(h['level'][1:])} {h['text']}" for h in page.headings[:10]]
        )

        content_snapshot = (
            f"Title: {page.title}\n\n"
            f"Headings:\n{heading_block}\n\n"
            f"Body excerpt:\n{page.text[:max_input_chars]}"
        )

        system_prompt = (
            "You are a precise content summariser. Given a scraped webpage, "
            "produce a concise structured summary covering: "
            "(1) Main topic, (2) Key points (bullet list), (3) Conclusion. "
            "Be factual and do not invent information not present in the source."
        )

        try:
            return self._ollama.generate_chat_response(
                messages=[{"role": "user", "content": content_snapshot}],
                model=self._summary_model,
                system_prompt=system_prompt,
            )
        except Exception as exc:
            logger.warning("Summarisation failed: %s", exc)
            return ""

    # ── Convenience helpers (standalone use) ──────────────────────────────────

    def scrape_text(self, url: str) -> str:
        """Shortcut: returns only the cleaned text string."""
        result = self.execute(url, extract=["text"])
        return result.data.text if result.success else result.error

    def scrape_headings(self, url: str) -> List[Dict[str, str]]:
        """Shortcut: returns only the heading list."""
        result = self.execute(url, extract=["headings"])
        return result.data.headings if result.success else []

    def scrape_tables(self, url: str) -> List[List[Dict[str, Any]]]:
        """Shortcut: returns only the extracted tables."""
        result = self.execute(url, extract=["tables"])
        return result.data.tables if result.success else []

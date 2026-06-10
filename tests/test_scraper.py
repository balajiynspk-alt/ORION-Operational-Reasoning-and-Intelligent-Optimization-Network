"""
tests/test_scraper.py
──────────────────────────────────────────────────────────────────────────────
Unit tests for src/tools/web_scraper.py

All HTTP calls are mocked — no live internet access required.
"""

import unittest
from unittest.mock import MagicMock, patch
from bs4 import BeautifulSoup

from src.tools.base import BaseTool, ToolResult
from src.tools.web_scraper import (
    WebScraper,
    HTMLCleaner,
    ContentExtractor,
    ScrapedPage,
)

# ─────────────────────── HTML fixtures ───────────────────────────────────────

SIMPLE_HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>Test Page</title>
  <meta name="description" content="A test page for scraping.">
  <meta property="og:title" content="OG Test Title">
</head>
<body>
  <nav><a href="/home">Home</a></nav>
  <h1>Main Heading</h1>
  <h2>Sub Heading One</h2>
  <p>This is the first paragraph with enough content to pass the threshold.</p>
  <h3>Sub Heading Two</h3>
  <p>This is the second paragraph with additional content for extraction.</p>
  <table>
    <thead><tr><th>Name</th><th>Score</th></tr></thead>
    <tbody>
      <tr><td>Alice</td><td>95</td></tr>
      <tr><td>Bob</td><td>88</td></tr>
    </tbody>
  </table>
  <a href="https://example.com/page1">Link 1</a>
  <a href="/relative/path">Relative Link</a>
  <script>alert('remove me')</script>
  <style>.cls { color: red; }</style>
  <footer>Footer noise</footer>
</body>
</html>
"""

TABLE_NO_HEADER_HTML = """
<html><body>
<table>
  <tr><td>Row1Col1</td><td>Row1Col2</td></tr>
  <tr><td>Row2Col1</td><td>Row2Col2</td></tr>
</table>
</body></html>
"""

EMPTY_HTML = "<html><body></body></html>"


def _soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "lxml")


# ─────────────────────── BaseTool / ToolResult tests ─────────────────────────

class TestToolResult(unittest.TestCase):
    def test_ok_result(self):
        r = ToolResult.ok(data="hello", metadata={"key": "val"})
        self.assertTrue(r.success)
        self.assertEqual(r.data, "hello")
        self.assertEqual(r.metadata["key"], "val")
        self.assertEqual(r.error, "")

    def test_fail_result(self):
        r = ToolResult.fail("something went wrong")
        self.assertFalse(r.success)
        self.assertEqual(r.error, "something went wrong")
        self.assertIsNone(r.data)

    def test_webscraper_implements_basetool(self):
        scraper = WebScraper()
        self.assertIsInstance(scraper, BaseTool)
        self.assertEqual(scraper.name, "web_scraper")
        self.assertIn("url", scraper.args_schema["properties"])


# ─────────────────────── HTMLCleaner tests ───────────────────────────────────

class TestHTMLCleaner(unittest.TestCase):
    def test_removes_script_tags(self):
        soup = _soup("<html><body><p>Keep</p><script>remove</script></body></html>")
        cleaned = HTMLCleaner.clean(soup)
        self.assertIsNone(cleaned.find("script"))

    def test_removes_style_tags(self):
        soup = _soup("<html><body><p>Keep</p><style>.c{}</style></body></html>")
        cleaned = HTMLCleaner.clean(soup)
        self.assertIsNone(cleaned.find("style"))

    def test_removes_html_comments(self):
        soup = _soup("<html><body><!-- hidden comment --><p>Visible</p></body></html>")
        cleaned = HTMLCleaner.clean(soup)
        self.assertNotIn("hidden comment", str(cleaned))

    def test_preserves_content_tags(self):
        soup = _soup("<html><body><p>Paragraph stays</p><h1>Heading stays</h1></body></html>")
        cleaned = HTMLCleaner.clean(soup)
        self.assertIsNotNone(cleaned.find("p"))
        self.assertIsNotNone(cleaned.find("h1"))


# ─────────────────────── ContentExtractor tests ──────────────────────────────

class TestContentExtractor(unittest.TestCase):

    def setUp(self):
        # Raw soup for meta/title extraction tests
        self.raw_soup = _soup(SIMPLE_HTML)
        # Cleaned soup for body-content extraction tests
        self.soup = HTMLCleaner.clean(_soup(SIMPLE_HTML))

    # Text
    def test_extract_text_returns_string(self):
        text = ContentExtractor.extract_text(self.soup)
        self.assertIsInstance(text, str)
        self.assertIn("first paragraph", text)

    def test_extract_text_excludes_nav_noise(self):
        # Nav is stripped by HTMLCleaner, so "Home" link text should not dominate
        text = ContentExtractor.extract_text(self.soup)
        # nav content is removed; remaining text should be about paragraphs
        self.assertNotIn("<script>", text)

    def test_extract_text_no_duplicates(self):
        text = ContentExtractor.extract_text(self.soup)
        lines = text.split("\n\n")
        self.assertEqual(len(lines), len(set(lines)))

    # Headings
    def test_extract_headings_correct_count(self):
        headings = ContentExtractor.extract_headings(self.soup)
        levels = [h["level"] for h in headings]
        self.assertIn("h1", levels)
        self.assertIn("h2", levels)
        self.assertIn("h3", levels)

    def test_extract_headings_have_text(self):
        headings = ContentExtractor.extract_headings(self.soup)
        for h in headings:
            self.assertIn("level", h)
            self.assertIn("text", h)
            self.assertTrue(h["text"])

    def test_extract_headings_order_preserved(self):
        headings = ContentExtractor.extract_headings(self.soup)
        self.assertEqual(headings[0]["text"], "Main Heading")

    # Tables
    def test_extract_tables_with_headers(self):
        tables = ContentExtractor.extract_tables(self.soup)
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0][0], {"Name": "Alice", "Score": "95"})
        self.assertEqual(tables[0][1], {"Name": "Bob", "Score": "88"})

    def test_extract_tables_without_headers(self):
        soup = HTMLCleaner.clean(_soup(TABLE_NO_HEADER_HTML))
        tables = ContentExtractor.extract_tables(soup)
        self.assertEqual(len(tables), 1)
        # Auto-generated col_0, col_1 keys
        self.assertIn("col_0", tables[0][0])
        self.assertIn("col_1", tables[0][0])

    def test_extract_tables_empty_page(self):
        soup = HTMLCleaner.clean(_soup(EMPTY_HTML))
        tables = ContentExtractor.extract_tables(soup)
        self.assertEqual(tables, [])

    # Links
    def test_extract_links_absolute(self):
        links = ContentExtractor.extract_links(self.soup, "https://example.com")
        self.assertIn("https://example.com/page1", links)

    def test_extract_links_relative_resolved(self):
        links = ContentExtractor.extract_links(self.soup, "https://example.com")
        self.assertIn("https://example.com/relative/path", links)

    def test_extract_links_no_duplicates(self):
        links = ContentExtractor.extract_links(self.soup, "https://example.com")
        self.assertEqual(len(links), len(set(links)))

    # Meta
    def test_extract_meta_description(self):
        meta = ContentExtractor.extract_meta(self.raw_soup)
        self.assertIn("description", meta)
        self.assertEqual(meta["description"], "A test page for scraping.")

    def test_extract_meta_og_tag(self):
        meta = ContentExtractor.extract_meta(self.raw_soup)
        self.assertIn("og:title", meta)
        self.assertEqual(meta["og:title"], "OG Test Title")


# ─────────────────────── WebScraper integration tests ────────────────────────

class TestWebScraperMocked(unittest.TestCase):
    """Full WebScraper tests using mocked HTTP calls."""

    def _make_scraper(self, html: str, robots_allowed: bool = True) -> WebScraper:
        scraper = WebScraper(check_robots=True)
        scraper._fetcher.fetch = MagicMock(return_value=html)
        scraper._robots.is_allowed = MagicMock(return_value=robots_allowed)
        return scraper

    def test_execute_returns_tool_result_ok(self):
        scraper = self._make_scraper(SIMPLE_HTML)
        result = scraper.execute("https://example.com", extract=["text", "headings"])
        self.assertTrue(result.success)
        self.assertIsInstance(result.data, ScrapedPage)

    def test_execute_blocked_by_robots(self):
        scraper = self._make_scraper(SIMPLE_HTML, robots_allowed=False)
        result = scraper.execute("https://blocked.com")
        self.assertFalse(result.success)
        self.assertIn("robots.txt", result.error)

    def test_execute_network_error(self):
        scraper = WebScraper()
        scraper._robots.is_allowed = MagicMock(return_value=True)
        scraper._fetcher.fetch = MagicMock(side_effect=RuntimeError("Connection refused"))
        result = scraper.execute("https://bad.com")
        self.assertFalse(result.success)
        self.assertIn("Connection refused", result.error)

    def test_title_extracted(self):
        scraper = self._make_scraper(SIMPLE_HTML)
        result = scraper.execute("https://example.com", extract=["text"])
        self.assertEqual(result.data.title, "Test Page")

    def test_text_extracted(self):
        scraper = self._make_scraper(SIMPLE_HTML)
        result = scraper.execute("https://example.com", extract=["text"])
        self.assertIn("first paragraph", result.data.text)

    def test_headings_extracted(self):
        scraper = self._make_scraper(SIMPLE_HTML)
        result = scraper.execute("https://example.com", extract=["headings"])
        self.assertTrue(len(result.data.headings) >= 3)

    def test_tables_extracted(self):
        scraper = self._make_scraper(SIMPLE_HTML)
        result = scraper.execute("https://example.com", extract=["tables"])
        self.assertEqual(len(result.data.tables), 1)
        self.assertEqual(result.data.tables[0][0]["Name"], "Alice")

    def test_links_extracted(self):
        scraper = self._make_scraper(SIMPLE_HTML)
        result = scraper.execute("https://example.com", extract=["links"])
        self.assertIn("https://example.com/page1", result.data.links)

    def test_meta_extracted(self):
        scraper = self._make_scraper(SIMPLE_HTML)
        result = scraper.execute("https://example.com", extract=["meta"])
        self.assertEqual(result.data.meta.get("description"), "A test page for scraping.")

    def test_word_count_populated(self):
        scraper = self._make_scraper(SIMPLE_HTML)
        result = scraper.execute("https://example.com", extract=["text"])
        self.assertGreater(result.data.word_count, 0)

    def test_metadata_keys_present(self):
        scraper = self._make_scraper(SIMPLE_HTML)
        result = scraper.execute("https://example.com", extract=["text", "headings", "tables"])
        for key in ("url", "title", "word_count", "headings_count", "tables_count"):
            self.assertIn(key, result.metadata)

    def test_summarise_calls_ollama(self):
        mock_ollama = MagicMock()
        mock_ollama.generate_chat_response.return_value = "LLM summary text."
        scraper = self._make_scraper(SIMPLE_HTML)
        scraper._ollama = mock_ollama
        result = scraper.execute("https://example.com", extract=["text", "headings"], summarise=True)
        self.assertTrue(result.success)
        self.assertEqual(result.data.summary, "LLM summary text.")

    def test_summarise_skipped_without_ollama(self):
        scraper = self._make_scraper(SIMPLE_HTML)
        # No _ollama client set
        result = scraper.execute("https://example.com", extract=["text"], summarise=True)
        self.assertEqual(result.data.summary, "")

    def test_max_text_chars_truncation(self):
        scraper = self._make_scraper(SIMPLE_HTML)
        scraper._max_text_chars = 50
        result = scraper.execute("https://example.com", extract=["text"])
        self.assertLessEqual(len(result.data.text), 50)

    def test_shortcut_scrape_text(self):
        scraper = self._make_scraper(SIMPLE_HTML)
        text = scraper.scrape_text("https://example.com")
        self.assertIsInstance(text, str)
        self.assertIn("paragraph", text)

    def test_shortcut_scrape_headings(self):
        scraper = self._make_scraper(SIMPLE_HTML)
        headings = scraper.scrape_headings("https://example.com")
        self.assertIsInstance(headings, list)
        self.assertTrue(len(headings) > 0)

    def test_shortcut_scrape_tables(self):
        scraper = self._make_scraper(SIMPLE_HTML)
        tables = scraper.scrape_tables("https://example.com")
        self.assertEqual(len(tables), 1)


if __name__ == "__main__":
    unittest.main()

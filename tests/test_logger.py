"""tests/test_logger.py — Unit tests for logger configuration."""

import logging
import os
import tempfile
import unittest

from src.utils.logger import setup_logger


class TestLogger(unittest.TestCase):

    def setUp(self):
        self.log_dir = tempfile.mkdtemp()
        self.log_file = os.path.join(self.log_dir, "test_assistant.log")

    def tearDown(self):
        # Clear root handlers to unlock log file
        logging.getLogger().handlers.clear()
        if os.path.exists(self.log_file):
            try:
                os.remove(self.log_file)
            except Exception:
                pass
        try:
            os.rmdir(self.log_dir)
        except Exception:
            pass

    def test_logger_creates_file_and_logs(self):
        """Verifies that setup_logger initializes and writes log entries to disk."""
        setup_logger(log_file=self.log_file, level=logging.INFO)
        
        logger = logging.getLogger("test_scope")
        logger.info("Log message for testing.")

        self.assertTrue(os.path.exists(self.log_file))
        
        with open(self.log_file, "r", encoding="utf-8") as f:
            content = f.read()
            self.assertIn("Log message for testing.", content)
            self.assertIn("test_scope", content)


if __name__ == "__main__":
    unittest.main()

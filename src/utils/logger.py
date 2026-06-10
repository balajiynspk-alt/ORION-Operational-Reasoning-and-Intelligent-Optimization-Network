"""
src/utils/logger.py
──────────────────────────────────────────────────────────────────────────────
Centralized logger setup for production.
Outputs both to standard error and to a rotating file in data/logs/assistant.log.
"""

import logging
import os
from logging.handlers import RotatingFileHandler

def setup_logger(log_file: str = "data/logs/assistant.log", level: int = logging.INFO) -> None:
    """Configures root logger to output to console and daily rotating file."""
    # Ensure logs directory exists
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(name)s:%(lineno)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Clear existing handlers to prevent duplicate logs
    if root_logger.handlers:
        root_logger.handlers.clear()

    # 1. Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # 2. Rotating File Handler (max 10MB per file, keep 5 backups)
    file_handler = RotatingFileHandler(
        log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    logging.info("Logging configured. File: %s", os.path.abspath(log_file))

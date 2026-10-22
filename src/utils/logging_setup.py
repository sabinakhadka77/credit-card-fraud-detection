"""
src/utils/logging_setup.py

Local file + console logging (Section 37). Logs login attempts, transactions,
predictions, fraud alerts, model training, report generation, and errors.
Never logs passwords or complete card numbers — callers must pass masked/hashed
values only.
"""

import logging
from logging.handlers import RotatingFileHandler

from config.settings import LOG_FILE_PATH, DEFAULT_LOG_LEVEL

_LOGGER_NAME = "fraud_detection_app"
_configured = False


def get_logger(name: str = _LOGGER_NAME, level: str | None = None) -> logging.Logger:
    """Return the shared application logger, configuring it once on first call.

    The active logging level can be changed at runtime from Settings
    (Section 33A); pass `level` (e.g. from app_settings) to reconfigure.
    """
    global _configured
    logger = logging.getLogger(name)

    if not _configured:
        logger.setLevel(level or DEFAULT_LOG_LEVEL)

        file_handler = RotatingFileHandler(
            LOG_FILE_PATH, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
        console_handler = logging.StreamHandler()

        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(fmt)
        console_handler.setFormatter(fmt)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        _configured = True

    if level:
        logger.setLevel(level)

    return logger


def set_log_level(level: str) -> None:
    """Update the running logger's level (called when Settings changes it)."""
    logging.getLogger(_LOGGER_NAME).setLevel(level)

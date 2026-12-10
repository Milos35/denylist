"""Logovanje u trades.log (i na konzolu). API ključevi se nikad ne ispisuju."""
from __future__ import annotations

import logging
import re
import time
from logging.handlers import RotatingFileHandler

import config

_SIGNATURE = re.compile(r"(signature=)[0-9a-fA-F]{16,}")
_MIN_SECRET_LEN = 8


def redact(text: str, secrets=()) -> str:
    """Zamenjuje poznate tajne i potpise zahteva sa ***."""
    for secret in secrets:
        if secret and len(secret) >= _MIN_SECRET_LEN:
            text = text.replace(secret, "***")
    return _SIGNATURE.sub(r"\1***", text)


class RedactingFormatter(logging.Formatter):
    """Redakcija se radi nad KONAČNIM tekstom, pa pokriva i stack trace-ove."""
    converter = time.gmtime

    def __init__(self, secrets=()):
        super().__init__("%(asctime)sZ %(levelname)-8s %(message)s", "%Y-%m-%d %H:%M:%S")
        self._secrets = tuple(secrets)

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record), self._secrets)


def setup_logging(secrets=(), log_file: str | None = None, console: bool = True) -> logging.Logger:
    logger = logging.getLogger("bot")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = RedactingFormatter(secrets)
    file_handler = RotatingFileHandler(log_file or config.LOG_FILE, maxBytes=1_000_000,
                                       backupCount=5, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    if console:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    return logger

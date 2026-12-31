from __future__ import annotations

import logging
import re

_SECRET_PATTERN = re.compile(r"gsk_[A-Za-z0-9_-]{8,}")


class SecretRedactionFilter(logging.Filter):
    """Mask Groq API keys if they ever appear in log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            if _SECRET_PATTERN.search(msg):
                record.msg = _SECRET_PATTERN.sub("gsk_***REDACTED***", msg)
                record.args = ()
        except Exception:
            pass
        return True


def configure_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        handler.addFilter(SecretRedactionFilter())
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            handler.addFilter(SecretRedactionFilter())
    root.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)

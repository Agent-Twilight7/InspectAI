"""Structured logging.

Pass key/value context with ``logger.info("msg", extra={"fields": {...}})``.
Plain-text output appends ``key=value`` pairs; set ``INSPECTAI_LOG_JSON=1``
to emit one JSON object per line instead.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone


class _PlainFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        fields = getattr(record, "fields", None)
        if fields:
            line += " | " + " ".join(f"{k}={v}" for k, v in fields.items())
        return line


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(getattr(record, "fields", None) or {})
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(level: str | None = None, json_format: bool | None = None) -> None:
    """Configure the root logger once; safe to call repeatedly."""
    level = (level or os.environ.get("INSPECTAI_LOG_LEVEL", "INFO")).upper()
    if json_format is None:
        json_format = os.environ.get("INSPECTAI_LOG_JSON", "0") == "1"
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        _JsonFormatter()
        if json_format
        else _PlainFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for noisy in ("httpx", "urllib3", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a module logger."""
    return logging.getLogger(name)

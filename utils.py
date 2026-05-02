"""
utils.py — CSV I/O helpers, logging wrappers, env-var loading, and sanitisation utilities.
"""
from __future__ import annotations

import csv
import html
import logging
import os
import re
import sys
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

OUTPUT_COLUMNS = [
    "issue", "subject", "company",
    "response", "product_area", "status", "request_type", "justification",
]

LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
DEBUG_LOG_PATH = LOG_DIR / "agent_debug.log"

_fmt = logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger writing INFO to stdout and DEBUG to the log file."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger                      

    logger.setLevel(logging.DEBUG)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(_fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(DEBUG_LOG_PATH, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(_fmt)
    logger.addHandler(fh)

    return logger


_log = get_logger("utils")



def load_env() -> str:
    """Load .env and return the GROQ_API_KEY, exiting cleanly if absent."""
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
    else:
        load_dotenv()                                         

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        print(
            "\n[ERROR] GROQ_API_KEY is not set.\n"
            "  • Copy .env.example → .env and add your key, OR\n"
            "  • export GROQ_API_KEY=gsk_...\n",
            file=sys.stderr,
        )
        sys.exit(1)
    return api_key


_HTML_TAG_RE = re.compile(r"<[^>]+>")

MAX_TICKET_CHARS = 2000                                   


def sanitise_ticket_text(text: str) -> str:
    """Strip HTML tags, escape XML/JSON special chars, and truncate to MAX_TICKET_CHARS."""
    text = _HTML_TAG_RE.sub("", text)
    text = html.escape(text, quote=False)
    return text[:MAX_TICKET_CHARS]


def strip_html(text: str) -> str:
    """Lightweight HTML stripper (no escaping) — used for BM25 / embedding queries."""
    return _HTML_TAG_RE.sub("", text)



def read_input_csv(path: str | Path) -> list[dict]:
    """Read the input CSV and return a list of raw dicts."""
    path = Path(path)
    if not path.exists():
        _log.error("Input CSV not found: %s", path)
        sys.exit(1)
    rows = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append({k.strip().lower(): (v or "").strip() for k, v in row.items()})
    _log.info("Loaded %d tickets from %s", len(rows), path)
    return rows


class CsvOutputWriter:
    """Write TicketOutput rows incrementally so partial results are always valid."""

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self._path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
        self._writer.writeheader()
        self._fh.flush()

    def write_row(self, row: dict) -> None:
        self._writer.writerow(row)
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def write_output_csv(path: str | Path, rows: list[dict]) -> None:
    """Write all rows at once (used in dry-run validation)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

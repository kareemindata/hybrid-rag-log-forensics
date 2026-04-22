"""HDFS log parser — regex-based extraction of structured fields."""

import re
from typing import Optional

HDFS_RE = re.compile(
    r"^(\d{6})\s+(\d{6})\s+(\d+)\s+(\w+)\s+([\w.$]+):\s+(.*)$"
)

ERROR_KEYWORDS = frozenset(["error", "fail", "exception", "timeout", "refused"])


def parse_line(line: str) -> Optional[dict]:
    """Parse a single HDFS log line into a structured dict."""
    line = line.strip()
    if not line:
        return None
    m = HDFS_RE.match(line)
    if not m:
        return None
    content = m.group(6).strip()
    level = m.group(4)
    return {
        "date": m.group(1),
        "time": m.group(2),
        "pid": m.group(3),
        "level": level,
        "component": m.group(5),
        "content": content,
        "has_error": level in ("WARN", "ERROR", "FATAL")
        or any(w in content.lower() for w in ERROR_KEYWORDS),
    }


def parse_hdfs_logs(log_path: str, max_lines: int = 2_000_000) -> list[dict]:
    """Parse HDFS log file, returning list of structured log entries."""
    entries = []
    with open(log_path, "r", errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            entry = parse_line(line)
            if entry is not None:
                entries.append(entry)
    return entries

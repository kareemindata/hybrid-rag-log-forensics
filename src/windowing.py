"""Two-phase window construction for HDFS log documents.

Phase 1: Group log lines by block ID for semantic coherence.
Phase 2: Sliding window over remaining lines + operation diversity top-up.
"""

import re
import random
from collections import Counter, defaultdict


_BLK_RE = re.compile(r"blk_[-]?\d+")


def get_blk(content: str) -> str | None:
    """Extract block ID from log content."""
    m = _BLK_RE.search(content)
    return m.group(0) if m else None


def _make_window(chunk: list[dict], wid: str, tid_to_op: dict, wtype: str = "block_id") -> dict:
    """Build a window dict from a chunk of log entries."""
    has_err = any(entry["has_error"] for entry in chunk)
    err_frac = sum(entry["has_error"] for entry in chunk) / len(chunk)
    op_cnt = Counter(tid_to_op.get(entry["template"], "other") for entry in chunk)
    dom_op = op_cnt.most_common(1)[0][0]
    return {
        "id": wid,
        "templates": [entry["template"] for entry in chunk],
        "template_texts": [entry["template_text"] for entry in chunk],
        "contents": [entry["content"] for entry in chunk],
        "levels": [entry["level"] for entry in chunk],
        "components": [entry["component"] for entry in chunk],
        "has_error": has_err,
        "error_fraction": err_frac,
        "op_counts": dict(op_cnt),
        "dom_block_op": dom_op,
        "n_lines": len(chunk),
        "window_type": wtype,
    }


def build_windows(
    lines: list[dict],
    tid_to_op: dict,
    min_blk: int = 1,
    max_blk: int = 200,
    total_cap: int = 20_000,
    per_op_cap: int = 3_000,
    win_size: int = 80,
    win_step: int = 40,
    top_up_thresh: int = 500,
) -> list[dict]:
    """Build document windows from parsed HDFS log entries.

    Phase 1: block-ID grouping for semantic coherence.
    Phase 2: sliding window over non-block lines + operation diversity top-up.
    """
    # Phase 1: block-ID windows
    blk_groups = defaultdict(list)
    no_blk = []
    for entry in lines:
        blk = get_blk(entry["content"])
        if blk:
            blk_groups[blk].append(entry)
        else:
            no_blk.append(entry)

    raw = []
    for blk, blk_lines in blk_groups.items():
        if len(blk_lines) < min_blk:
            continue
        blk_lines = sorted(blk_lines, key=lambda x: (x["date"], x["time"], x["pid"]))
        safe_id = re.sub(r"[^A-Za-z0-9]", "", blk)[:14]
        if len(blk_lines) <= max_blk:
            raw.append(_make_window(blk_lines, f"B{safe_id}", tid_to_op))
        else:
            step = max_blk // 2
            for si, start in enumerate(range(0, len(blk_lines), step)):
                chunk = blk_lines[start : start + max_blk]
                if len(chunk) < min_blk:
                    break
                raw.append(_make_window(chunk, f"B{safe_id}s{si}", tid_to_op))

    # Phase 2: sliding windows over non-block lines
    if no_blk:
        no_blk.sort(key=lambda x: (x["date"], x["time"]))
        for si, start in enumerate(range(0, len(no_blk), win_step)):
            chunk = no_blk[start : start + win_size]
            if len(chunk) < min_blk:
                break
            raw.append(_make_window(chunk, f"S{si:05d}", tid_to_op, wtype="sliding"))

    # Deduplicate and cap per operation type
    op_counts = Counter()
    windows = []
    random.shuffle(raw)
    for w in raw:
        op = w["dom_block_op"]
        if op_counts[op] >= per_op_cap:
            continue
        op_counts[op] += 1
        windows.append(w)
        if len(windows) >= total_cap:
            break

    # Top-up: ensure minority operations are represented
    minority_ops = {op for op, cnt in op_counts.items() if cnt < top_up_thresh}
    if minority_ops:
        for w in raw:
            if w in windows:
                continue
            if w["dom_block_op"] in minority_ops:
                windows.append(w)
                op_counts[w["dom_block_op"]] += 1
                if len(windows) >= total_cap:
                    break

    return windows

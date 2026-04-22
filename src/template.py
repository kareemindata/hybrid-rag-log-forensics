"""Template extraction and operation classification for HDFS logs."""

import hashlib
import re
from collections import Counter


def extract_template(content: str) -> str:
    """Replace variable tokens with placeholders to extract log template."""
    t = content
    t = re.sub(r"blk_[-]?\d+", "<BLK>", t)
    t = re.sub(r"\d+\.\d+\.\d+\.\d+:\d+", "<IP>:<PORT>", t)
    t = re.sub(r"\d+\.\d+\.\d+\.\d+", "<IP>", t)
    t = re.sub(r"/[\w/.-]+", "<PATH>", t)
    t = re.sub(r"0x[0-9a-fA-F]+", "<HEX>", t)
    t = re.sub(r"\b\d{5,}\b", "<NUM>", t)
    t = re.sub(r"\b\d{2,4}\b", "<N>", t)
    t = re.sub(r"\b\d\b", "<D>", t)
    return " ".join(t.split())


def make_tid(tmpl: str) -> str:
    """Generate deterministic 8-char template ID from template string."""
    return "T" + hashlib.md5(tmpl.encode()).hexdigest()[:8]


def classify_op(template_text: str) -> str:
    """Classify a template into an HDFS operation category."""
    t = template_text.lower()
    if "receiving block" in t or "received block" in t:
        return "replication"
    if "blockmap updated" in t or "addstoredblock" in t:
        return "replication"
    if "packetresponder" in t:
        return "replication"
    if "served block" in t:
        return "serving"
    if "exception while serving" in t or "got exception" in t:
        return "serving_error"
    if "allocateblock" in t or "allocate" in t:
        return "allocation"
    if "invalidset" in t or "deleting block" in t:
        return "deletion"
    if "verification" in t:
        return "verification"
    return "other"


def extract_templates(lines: list[dict]) -> tuple[dict, dict, dict]:
    """Extract templates from parsed log lines.

    Returns:
        template_map: raw_template_str -> tid
        template_lookup: tid -> raw_template_str
        tid_to_op: tid -> operation_category
    """
    template_map = {}
    template_lookup = {}

    for entry in lines:
        tmpl = extract_template(entry["content"])
        if tmpl not in template_map:
            tid = make_tid(tmpl)
            template_map[tmpl] = tid
            template_lookup[tid] = tmpl
        entry["template"] = template_map[tmpl]
        entry["template_text"] = tmpl

    tid_to_op = {tid: classify_op(txt) for tid, txt in template_lookup.items()}
    return template_map, template_lookup, tid_to_op


def get_template_stats(lines: list[dict]) -> dict:
    """Compute template frequency statistics."""
    tc = Counter(entry["template"] for entry in lines)
    return {
        "n_templates": len(tc),
        "top_10": tc.most_common(10),
        "total_lines": len(lines),
    }

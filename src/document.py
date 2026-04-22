"""Document construction — builds sparse (BM25) and dense representations from windows."""

import re
from collections import Counter


def _extract_keywords(content: str, max_words: int = 10) -> list[str]:
    """Extract informative keywords from log content."""
    text = re.sub(r"blk_[-]?\d+", "", content)
    text = re.sub(r"\d+\.\d+\.\d+\.\d+", "", text)
    text = re.sub(r"\d+", "", text)
    words = re.findall(r"[a-zA-Z]{3,}", text)
    stop = {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "has", "have", "had", "not", "but", "its", "can", "block", "data", "node", "name",
    }
    return [w.lower() for w in words if w.lower() not in stop][:max_words]


def _comp_nl_words(components: Counter) -> str:
    """Convert component names to plain English for BM25 matching.
    e.g. dfs.DataNode$PacketResponder -> datanode packetresponder
    """
    words = []
    for comp in components:
        parts = re.split(r"[$.]", comp.lower().replace("dfs.", ""))
        words.extend(p for p in parts if len(p) >= 3)
    return " ".join(words)


def _op_nl_words(op_counts: dict) -> str:
    """Convert operation codes to natural-language tokens for BM25."""
    tokens = []
    for op in op_counts:
        tokens.extend(op.replace("_", " ").split())
    return " ".join(tokens)


def build_docs(windows: list[dict]) -> tuple[list[str], list[str], list[str], list[dict]]:
    """Build sparse and dense document representations from windows.

    Returns:
        sparse_docs: BM25-optimized text (template IDs, counts, component tokens)
        dense_docs: Natural language text for embedding models
        doc_ids: Unique document identifiers
        doc_meta: Metadata dicts for each document
    """
    sparse_docs, dense_docs, doc_ids, doc_meta = [], [], [], []

    for w in windows:
        tmpls = w["templates"]
        tc = Counter(tmpls)
        lc = Counter(w["levels"])
        cc = Counter(w["components"])
        utmpls = sorted(set(tmpls))
        dom_comp = cc.most_common(1)[0][0]
        is_err = w["has_error"]
        opc = w["op_counts"]
        dom_op = w["dom_block_op"]

        # Sparse representation (BM25-optimized)
        tseq = " ".join(tmpls[:80])
        ctoks = " ".join(f"{t}x{c}" for t, c in sorted(tc.items()))
        utxt = " ".join(utmpls)
        bigs = " ".join(sorted(
            f"{a}_{b}" for a, b in zip(list(tc.keys()), list(tc.keys())[1:])
            if tc[a] >= 2 and tc[b] >= 2
        ))

        comp_tags = " ".join(f"COMP_{c}" for c in cc)
        dom_tag = f"DOM_{dom_comp}"
        op_tags = " ".join(f"DOMOP_{dom_op}" for _ in range(3))
        err_tag = "HAS_ERROR WARN_OR_FAULT" if is_err else "NORMAL_OPS"
        lvl_tags = " ".join(f"LVL_{lvl}" for lvl in lc)
        n_unique = len(utmpls)
        utmpl_tag = f"UTMPL{n_unique}"

        # NL enrichment (Option E)
        nl_comp = _comp_nl_words(cc)
        nl_ops = _op_nl_words(opc)

        sparse = (
            f"{tseq} {ctoks} {utxt} {bigs} "
            f"{comp_tags} {dom_tag} {op_tags} {err_tag} {lvl_tags} {utmpl_tag} "
            f"{nl_comp} {nl_ops}"
        )

        # Dense representation (natural language)
        sample_lines = w["contents"][:5]
        kw = _extract_keywords(" ".join(sample_lines))
        kw_str = ", ".join(kw[:8]) if kw else "general HDFS operations"

        dense = (
            f"HDFS log window with {w['n_lines']} lines. "
            f"Dominant component: {dom_comp}. "
            f"Primary operation: {dom_op}. "
            f"{'Contains errors/warnings. ' if is_err else ''}"
            f"Templates: {n_unique} unique types. "
            f"Keywords: {kw_str}. "
            f"Sample: {' | '.join(sample_lines[:3])}"
        )

        sparse_docs.append(sparse)
        dense_docs.append(dense)
        doc_ids.append(w["id"])
        doc_meta.append({
            "id": w["id"],
            "n_lines": w["n_lines"],
            "n_unique": n_unique,
            "dom_comp": dom_comp,
            "dom_block_op": dom_op,
            "has_error": is_err,
            "error_fraction": w["error_fraction"],
            "templates": list(utmpls),
            "template_set_frozen": frozenset(utmpls),
            "tmpl_counts": dict(tc),
            "components": dict(cc),
            "op_counts": opc,
        })

    return sparse_docs, dense_docs, doc_ids, doc_meta

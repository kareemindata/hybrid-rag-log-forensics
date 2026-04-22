"""Structured prompt templates for HDFS log analysis generation."""


SYSTEM_PROMPT = (
    "You are an expert HDFS log analyst. "
    "You ONLY draw conclusions from the log windows provided by the user. "
    "You never invent block IDs, template codes, or IP addresses not visible "
    "in the provided windows. You always cite specific window IDs."
)

USER_PROMPT_TEMPLATE = (
    "You have retrieved {n_windows} log windows: {window_ids}\n\n"
    "LOG WINDOWS:\n{context}\n\n"
    "QUERY: {query}\n\n"
    "Write a structured analytical response of 250-400 words. "
    "For EACH section, cite the specific window ID(s) that support your claim "
    "(e.g. [W001234]). Note any differences BETWEEN windows.\n\n"
    "PATTERNS: What recurring log templates or event sequences appear?\n"
    "ROOT CAUSE: What is the likely root cause or trigger?\n"
    "COMPONENTS: Which HDFS components are involved and what are their roles?\n"
    "OPERATIONS: What block operations (replication, serving, deletion, etc.) are occurring?\n"
    "SUMMARY: Concise operational summary with key findings."
)

FLAN_T5_PROMPT_TEMPLATE = (
    "Context: {context}\n\n"
    "Question: {query}\n\n"
    "Describe HDFS components, block operations, any errors. "
    "Use only information from the context above. "
    "List TEMPLATES, COMPONENTS, OPERATIONS, and SUMMARY."
)

# For HF Inference API (simple string prompt)
INFERENCE_API_PROMPT_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{user}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def build_qwen_messages(query: str, context: str, window_ids: list[str]) -> list[dict]:
    """Build Qwen2.5 chat messages for structured log analysis."""
    win_id_str = ", ".join(window_ids) if window_ids else "none retrieved"
    user_msg = USER_PROMPT_TEMPLATE.format(
        n_windows=len(window_ids),
        window_ids=win_id_str,
        context=context,
        query=query,
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def build_inference_api_prompt(query: str, context: str, window_ids: list[str]) -> str:
    """Build a single string prompt for HF Inference API."""
    win_id_str = ", ".join(window_ids) if window_ids else "none retrieved"
    user_msg = USER_PROMPT_TEMPLATE.format(
        n_windows=len(window_ids),
        window_ids=win_id_str,
        context=context,
        query=query,
    )
    return INFERENCE_API_PROMPT_TEMPLATE.format(
        system=SYSTEM_PROMPT,
        user=user_msg,
    )

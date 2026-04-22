"""LLM generation layer — local model or HF Inference API."""

import os
import json

try:
    import requests
except ImportError:
    requests = None

from .prompts import build_qwen_messages, build_inference_api_prompt, SYSTEM_PROMPT


class InferenceAPIGenerator:
    """Generate answers using HF Inference API (no GPU required)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        timeout: int = 120,
    ):
        self.model_id = model_id
        self.api_url = f"https://api-inference.huggingface.co/models/{model_id}"
        self.timeout = timeout
        self.token = os.environ.get("HF_TOKEN", "")

    def generate(
        self,
        query: str,
        context: str,
        window_ids: list[str],
        max_new_tokens: int = 512,
    ) -> str:
        """Generate analysis using HF Inference API."""
        if requests is None:
            return "[requests library not installed]"

        messages = build_qwen_messages(query, context, window_ids)
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        payload = {
            "inputs": messages,
            "parameters": {
                "max_new_tokens": max_new_tokens,
                "temperature": 0.1,
                "repetition_penalty": 1.15,
                "return_full_text": False,
            },
        }

        try:
            resp = requests.post(
                self.api_url, headers=headers, json=payload, timeout=self.timeout
            )
            resp.raise_for_status()
            result = resp.json()
            if isinstance(result, list) and len(result) > 0:
                return result[0].get("generated_text", "").strip()
            return str(result)
        except Exception as e:
            return f"[Generation failed: {e}]"

    @property
    def available(self) -> bool:
        """Check if the Inference API is reachable."""
        if requests is None:
            return False
        try:
            headers = {}
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
            resp = requests.get(self.api_url, headers=headers, timeout=10)
            return resp.status_code in (200, 503)  # 503 = model loading
        except Exception:
            return False


def build_context_string(
    docs: list[tuple[str, float]],
    doc_id_to_text: dict[str, str],
    max_words_per_doc: int = 200,
    top_n: int = 5,
) -> tuple[str, list[str]]:
    """Build context string from retrieved documents.

    Returns:
        context: Formatted context string
        window_ids: Short window IDs used
    """
    parts = []
    window_ids = []

    for doc_id, _score in docs[:top_n]:
        text = doc_id_to_text.get(doc_id, "")
        if not text:
            continue
        short_id = f"W{doc_id[-6:]}"
        window_ids.append(short_id)
        clipped = " ".join(text.split()[:max_words_per_doc])
        parts.append(f"[{short_id}]: {clipped}")

    return "\n".join(parts), window_ids

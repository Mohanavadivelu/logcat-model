"""HTTP inference backends for serving AutoLog-R1 GGUF via Ollama or LM Studio."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Protocol, Sequence
from urllib import request

from tokenizer.tokenizer_utils import EOS_TOKEN, JSON_END_TOKEN


DEFAULT_STOP_SEQUENCES: tuple[str, ...] = (JSON_END_TOKEN, EOS_TOKEN)


class TextGenerationBackend(Protocol):
    """Minimal protocol for pluggable inference backends (PyTorch, Ollama, LM Studio)."""

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 160,
        temperature: float = 0.0,
    ) -> str: ...


def _post_json(
    url: str,
    payload: Dict[str, Any],
    *,
    headers: Optional[Dict[str, str]] = None,
    timeout_sec: float = 60.0,
) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = request.Request(url, data=body, headers=req_headers, method="POST")
    with request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


class OllamaBackend:
    """Calls a local Ollama server (/api/generate with raw=True) while preserving special tokens."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:11434",
        stop: Sequence[str] = DEFAULT_STOP_SEQUENCES,
        timeout_sec: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.stop = list(stop)
        self.timeout_sec = timeout_sec

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 160,
        temperature: float = 0.0,
    ) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "options": {
                "temperature": float(temperature),
                "num_predict": int(max_new_tokens),
                "stop": self.stop,
            },
        }
        data = _post_json(
            f"{self.base_url}/api/generate",
            payload,
            timeout_sec=self.timeout_sec,
        )
        return str(data.get("response", ""))


class OpenAICompatibleBackend:
    """Calls LM Studio (http://localhost:1234/v1) or llama-server /completions endpoints."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:1234/v1",
        api_key: Optional[str] = None,
        stop: Sequence[str] = DEFAULT_STOP_SEQUENCES,
        timeout_sec: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.stop = list(stop)
        self.timeout_sec = timeout_sec

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 160,
        temperature: float = 0.0,
    ) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "stop": self.stop,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        data = _post_json(
            f"{self.base_url}/completions",
            payload,
            headers=headers,
            timeout_sec=self.timeout_sec,
        )
        choices = data.get("choices") or []
        if not choices:
            return ""
        return str(choices[0].get("text", ""))

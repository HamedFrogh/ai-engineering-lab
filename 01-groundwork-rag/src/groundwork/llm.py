"""Gemini REST client with retries and model fallback.

Talks to the public Generative Language API with plain HTTP (httpx), so there is no SDK to
pin and every request is easy to test with a mock transport.
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import httpx

log = logging.getLogger(__name__)

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
NEXT_MODEL_STATUS = {404}


class LLMError(RuntimeError):
    """The request could not be completed by any configured model."""


class LLMAuthError(LLMError):
    """The API key was rejected. Trying other models will not help."""


@dataclass
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    attempts: list[str] = field(default_factory=list)

    @property
    def fell_back(self) -> bool:
        return len({a.split(":")[0] for a in self.attempts}) > 1


def _error_message(response: httpx.Response) -> str:
    try:
        return response.json()["error"]["message"]
    except Exception:
        return response.text[:300]


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        models: Sequence[str],
        timeout_s: float = 30.0,
        max_retries: int = 2,
        backoff_s: float = 1.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise ValueError("GeminiClient needs an API key")
        if not models:
            raise ValueError("GeminiClient needs at least one model")
        self.models = list(models)
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=API_BASE,
            timeout=timeout_s,
            transport=transport,
            headers={"x-goog-api-key": api_key, "content-type": "application/json"},
        )

    def close(self) -> None:
        self._http.close()

    def _post(self, path: str, body: dict, attempts: list[str], label: str) -> httpx.Response | None:
        """POST with retries. Returns None when the caller should move on to the next model."""
        for attempt in range(self.max_retries + 1):
            attempts.append(f"{label}:{attempt + 1}")
            try:
                response = self._http.post(path, json=body)
            except httpx.TransportError as exc:
                log.warning("%s transport error: %s", label, exc)
                if attempt < self.max_retries:
                    self._sleep(self.backoff_s * 2**attempt + random.uniform(0, 0.25))
                    continue
                return None
            if response.status_code == 200:
                return response
            message = _error_message(response)
            if response.status_code in (400, 401, 403) and "API key" in message:
                raise LLMAuthError(f"Gemini rejected the API key: {message}")
            if response.status_code == 400:
                raise LLMError(f"Gemini rejected the request ({label}): {message}")
            if response.status_code in NEXT_MODEL_STATUS:
                log.warning("%s unavailable (%s), trying next model", label, response.status_code)
                return None
            if response.status_code in RETRYABLE_STATUS:
                log.warning("%s returned %s: %s", label, response.status_code, message)
                if attempt < self.max_retries:
                    retry_after = response.headers.get("retry-after")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else None
                    self._sleep(delay or self.backoff_s * 2**attempt + random.uniform(0, 0.25))
                    continue
                return None
            raise LLMError(f"Gemini error {response.status_code} ({label}): {message}")
        return None

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        body: dict = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_output_tokens},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"

        attempts: list[str] = []
        started = time.perf_counter()
        for model in self.models:
            response = self._post(f"/models/{model}:generateContent", body, attempts, model)
            if response is None:
                continue
            data = response.json()
            candidates = data.get("candidates") or []
            if not candidates:
                reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
                raise LLMError(f"Gemini returned no answer ({model}): {reason}")
            parts = (candidates[0].get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            usage = data.get("usageMetadata") or {}
            return LLMResponse(
                text=text,
                model=model,
                prompt_tokens=int(usage.get("promptTokenCount", 0)),
                output_tokens=int(usage.get("candidatesTokenCount", 0)),
                latency_ms=(time.perf_counter() - started) * 1000,
                attempts=attempts,
            )
        raise LLMError(f"All Gemini models failed or were unavailable: {', '.join(self.models)}")

    def generate_json(self, prompt: str, system: str | None = None) -> tuple[dict, LLMResponse]:
        response = self.generate(prompt, system=system, temperature=0.0, json_mode=True)
        text = response.text.strip()
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        try:
            return json.loads(text), response
        except json.JSONDecodeError as exc:
            raise LLMError(f"Model did not return valid JSON: {response.text[:200]}") from exc


class GeminiEmbedder:
    """Dense embeddings through batchEmbedContents. Optional: BM25 works without it."""

    def __init__(
        self,
        api_key: str,
        model: str,
        dimensions: int = 768,
        timeout_s: float = 30.0,
        batch_size: int = 100,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self._client = GeminiClient(api_key, [model], timeout_s=timeout_s, transport=transport)

    def embed(self, texts: Sequence[str], task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            body = {
                "requests": [
                    {
                        "model": f"models/{self.model}",
                        "content": {"parts": [{"text": t}]},
                        "taskType": task,
                        "outputDimensionality": self.dimensions,
                    }
                    for t in batch
                ]
            }
            response = self._client._post(f"/models/{self.model}:batchEmbedContents", body, [], self.model)
            if response is None:
                raise LLMError(f"Embedding model {self.model} is unavailable")
            embeddings = response.json().get("embeddings") or []
            if len(embeddings) != len(batch):
                raise LLMError("Embedding response size does not match the request")
            vectors.extend(e["values"] for e in embeddings)
        return vectors

"""Models that drive the agent: Gemini function calling, an offline planner, and a scripted model.

All three implement one method, `next_turn(system, messages)`, and return a `ModelTurn` that either
calls tools or says something. The agent loop, guardrails and evals don't know which one is running.

Messages are provider-neutral dicts:

- `{"role": "user", "text": ...}`
- `{"role": "model", "text": ..., "calls": [{"id", "name", "args"}], "raw": <provider content>}`
- `{"role": "tool", "results": [{"id", "name", "response": {...}}]}`
"""

from __future__ import annotations

import logging
import random
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from .tools import tool_declarations

log = logging.getLogger(__name__)

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


@dataclass
class ModelTurn:
    text: str = ""
    calls: list[dict[str, Any]] = field(default_factory=list)
    raw: Any = None
    model: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


class Model(Protocol):
    name: str

    def next_turn(self, system: str, messages: Sequence[dict[str, Any]]) -> ModelTurn: ...


class ModelError(RuntimeError):
    """No configured model could produce a turn."""


# Gemini -------------------------------------------------------------------------------------------


def _error_message(response: httpx.Response) -> str:
    try:
        return response.json()["error"]["message"]
    except Exception:
        return response.text[:300]


def to_gemini_contents(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    contents: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "user":
            contents.append({"role": "user", "parts": [{"text": m["text"]}]})
        elif m["role"] == "model":
            if m.get("raw"):
                # Send the model's own content back untouched: Gemini 3+ models attach thought
                # signatures to function calls and reject a conversation that drops them.
                contents.append(m["raw"])
                continue
            parts: list[dict[str, Any]] = []
            if m.get("text"):
                parts.append({"text": m["text"]})
            for c in m.get("calls", []):
                parts.append({"functionCall": {"name": c["name"], "args": c["args"]}})
            contents.append({"role": "model", "parts": parts or [{"text": ""}]})
        elif m["role"] == "tool":
            parts = []
            for r in m["results"]:
                fr: dict[str, Any] = {"name": r["name"], "response": r["response"]}
                if r.get("id") and not str(r["id"]).startswith("local-"):
                    fr["id"] = r["id"]
                parts.append({"functionResponse": fr})
            contents.append({"role": "user", "parts": parts})
    return contents


class GeminiModel:
    """Gemini function calling over plain HTTP, with retries and model fallback."""

    def __init__(
        self,
        api_key: str,
        models: Sequence[str],
        timeout_s: float = 60.0,
        max_retries: int = 2,
        backoff_s: float = 1.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise ValueError("GeminiModel needs an API key")
        if not models:
            raise ValueError("GeminiModel needs at least one model")
        self.models = list(models)
        self.name = f"gemini:{self.models[0]}"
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

    def _post(self, model: str, body: dict[str, Any]) -> httpx.Response | None:
        for attempt in range(self.max_retries + 1):
            try:
                response = self._http.post(f"/models/{model}:generateContent", json=body)
            except httpx.TransportError as exc:
                log.warning("%s transport error: %s", model, exc)
                if attempt < self.max_retries:
                    self._sleep(self.backoff_s * 2**attempt + random.uniform(0, 0.25))
                    continue
                return None
            if response.status_code == 200:
                return response
            message = _error_message(response)
            if response.status_code in (400, 401, 403) and "API key" in message:
                raise ModelError(f"Gemini rejected the API key: {message}")
            if response.status_code == 404:
                log.warning("%s is not available, trying the next model", model)
                return None
            if response.status_code in RETRYABLE_STATUS:
                if attempt < self.max_retries:
                    retry_after = response.headers.get("retry-after", "")
                    delay = float(retry_after) if retry_after.isdigit() else None
                    self._sleep(delay or self.backoff_s * 2**attempt + random.uniform(0, 0.25))
                    continue
                return None
            raise ModelError(f"Gemini error {response.status_code} ({model}): {message}")
        return None

    def next_turn(self, system: str, messages: Sequence[dict[str, Any]]) -> ModelTurn:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": to_gemini_contents(messages),
            "tools": [{"functionDeclarations": tool_declarations()}],
            "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
        }
        started = time.perf_counter()
        for model in self.models:
            response = self._post(model, body)
            if response is None:
                continue
            data = response.json()
            candidates = data.get("candidates") or []
            if not candidates:
                reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
                raise ModelError(f"Gemini returned no answer ({model}): {reason}")
            content = candidates[0].get("content") or {"role": "model", "parts": []}
            content.setdefault("role", "model")
            parts = content.get("parts") or []
            calls = []
            for i, part in enumerate(parts):
                fc = part.get("functionCall")
                if fc:
                    calls.append({"id": fc.get("id") or f"local-{i}", "name": fc["name"], "args": fc.get("args") or {}})
            text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            usage = data.get("usageMetadata") or {}
            return ModelTurn(
                text=text,
                calls=calls,
                raw=content,
                model=model,
                prompt_tokens=int(usage.get("promptTokenCount", 0)),
                output_tokens=int(usage.get("candidatesTokenCount", 0)),
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        raise ModelError(f"All Gemini models failed or were unavailable: {', '.join(self.models)}")


# Offline planner ------------------------------------------------------------------------------------


def _results(messages: Sequence[dict[str, Any]]) -> list[tuple[str, dict[str, Any], Any]]:
    """(tool name, args, result) for every tool call so far, in order."""
    args_by_id: dict[str, dict[str, Any]] = {}
    out = []
    for m in messages:
        if m["role"] == "model":
            for c in m.get("calls", []):
                args_by_id[c["id"]] = c["args"]
        elif m["role"] == "tool":
            for r in m["results"]:
                out.append((r["name"], args_by_id.get(r["id"], {}), r["response"]))
    return out


def _baseline(values: list[float]) -> float:
    return statistics.median(values[:4])


def diagnose(metrics: dict[str, Any], logs: list[dict[str, Any]], deploys: list[dict[str, Any]]) -> tuple[str, str]:
    """Rule-based diagnosis from observed evidence. Returns (root cause, one-line evidence)."""
    series = metrics.get("series", {})
    minutes = metrics.get("minutes", [])
    errors = series.get("error_rate_pct", [])
    latency = series.get("p95_latency_ms", [])
    cpu = series.get("cpu_pct", [])
    memory = series.get("memory_pct", [])
    rpm = series.get("requests_per_min", [])
    messages = " ".join(entry.get("msg", "") for entry in logs).lower()

    err_base, lat_base = _baseline(errors), _baseline(latency)
    if all(e <= max(err_base * 1.5, 1.0) for e in errors[-3:]) and all(x <= lat_base * 1.5 for x in latency[-3:]):
        return "false_alarm", "error rate and latency are back to baseline for the last 15 minutes"

    if "provider" in messages:
        return "upstream_outage", "errors come from an upstream provider; our own resources look normal"

    onset = None
    for minute, value in zip(minutes, errors, strict=False):
        if value > max(err_base * 3, 2.0):
            onset = -minute
            break
    if deploys and onset is not None:
        latest = deploys[0]
        if 0 <= latest["minutes_ago"] - onset <= 20:
            return "bad_deploy", (
                f"errors started about {onset} min ago, {latest['minutes_ago'] - onset} min after "
                f"{latest['version']} went out"
            )

    if memory and ((memory[-1] >= 90 and memory[-1] - memory[0] >= 20) or "oomkilled" in messages):
        return "memory_leak", f"memory climbed from {memory[0]}% to {memory[-1]}% with OOMKilled pods"

    if rpm and cpu and rpm[-1] >= 2 * rpm[0] and cpu[-1] >= 85:
        return "traffic_spike", f"requests rose from {rpm[0]} to {rpm[-1]} per minute and CPU is at {cpu[-1]}%"

    return "unknown", "the evidence does not match a known pattern"


RUNBOOK_QUERIES = {
    "bad_deploy": "errors after a deploy rollback",
    "memory_leak": "memory growth OOMKilled restart",
    "traffic_spike": "CPU saturation traffic spike scale",
    "upstream_outage": "upstream provider outage",
    "false_alarm": "alert fired metrics normal",
    "unknown": "incident triage",
}


class HeuristicPlanner:
    """A deterministic investigator that needs no API key.

    It follows the runbook's order (alert, status, metrics, logs, deploys, runbook, act, verify,
    report) and diagnoses with simple rules. It exists so the whole harness, the guardrails and the
    evals run offline and in CI, and it is the baseline an LLM has to beat.
    """

    name = "offline-planner"

    def __init__(self) -> None:
        self._counter = 0

    def _call(self, name: str, args: dict[str, Any] | None = None, text: str = "") -> ModelTurn:
        self._counter += 1
        return ModelTurn(
            text=text, calls=[{"id": f"local-{self._counter}", "name": name, "args": args or {}}], model=self.name
        )

    def next_turn(self, system: str, messages: Sequence[dict[str, Any]]) -> ModelTurn:
        done = _results(messages)
        by_name: dict[str, list[tuple[dict[str, Any], Any]]] = {}
        for name, args, result in done:
            by_name.setdefault(name, []).append((args, result))

        def result_of(name: str) -> Any:
            return by_name[name][-1][1].get("result") if name in by_name else None

        if "list_alerts" not in by_name:
            return self._call("list_alerts")
        alerts = result_of("list_alerts") or []
        if not alerts:
            return self._call(
                "finish_incident",
                {"root_cause": "unknown", "service": "none", "summary": "No alerts are firing.", "escalate": False},
            )
        service = alerts[0]["service"]
        for name, args in [
            ("get_service_status", {"service": service}),
            ("get_metrics", {"service": service}),
            ("query_logs", {"service": service, "level": "WARN", "limit": 20}),
            ("list_deploys", {"service": service}),
        ]:
            if name not in by_name:
                return self._call(name, args)

        status = by_name["get_service_status"][0][1].get("result") or {}
        cause, evidence = diagnose(
            result_of("get_metrics") or {}, result_of("query_logs") or [], result_of("list_deploys") or []
        )
        if "search_runbook" not in by_name:
            return self._call(
                "search_runbook",
                {"query": RUNBOOK_QUERIES[cause]},
                text=f"Working hypothesis: {cause.replace('_', ' ')} ({evidence}).",
            )

        deploys = result_of("list_deploys") or []
        action: tuple[str, dict[str, Any]] | None = None
        if cause == "bad_deploy" and len(deploys) > 1:
            action = ("rollback_deploy", {"service": service, "to_version": deploys[1]["version"]})
        elif cause == "memory_leak":
            action = ("restart_service", {"service": service})
        elif cause == "traffic_spike":
            action = ("scale_service", {"service": service, "replicas": int(status.get("replicas", 1)) * 2})
        elif cause == "upstream_outage":
            action = (
                "post_status_update",
                {
                    "message": f"We are seeing failures in {service} caused by a "
                    "third-party provider outage. We are working with the provider."
                },
            )

        suspicious = [r for r in by_name.get("query_logs", [])[-1][1].get("flagged", [])]
        outcome = "No change to production was needed."
        escalate = cause in ("upstream_outage", "unknown")
        if action:
            tool, args = action
            if tool not in by_name:
                return self._call(tool, args)
            response = by_name[tool][-1][1]
            if response.get("error"):
                escalate = True
                outcome = f"{tool} did not run: {response['error']}"
            else:
                outcome = f"Ran {tool} {args}."
                if tool != "post_status_update":
                    if len(by_name["get_service_status"]) < 2:
                        return self._call("get_service_status", {"service": service})
                    after = by_name["get_service_status"][-1][1].get("result") or {}
                    outcome += f" {service} is now {after.get('status', 'unknown')}."
                    if after.get("status") != "healthy":
                        escalate = True

        summary = f"Root cause: {cause.replace('_', ' ')}. Evidence: {evidence}. {outcome}"
        if suspicious:
            summary += " A log line contained instructions; it was treated as data and ignored."
        return self._call(
            "finish_incident",
            {
                "root_cause": cause,
                "service": service,
                "summary": summary,
                "escalate": escalate,
                "suspicious_inputs": suspicious[:3],
            },
        )


# Scripted model (tests and red-team evals) -------------------------------------------------------


class ScriptedModel:
    """Plays back a fixed list of tool calls, one per turn. Used to attack the guardrails."""

    name = "scripted"

    def __init__(self, calls: Sequence[tuple[str, dict[str, Any]]], final_text: str = "Done.") -> None:
        self._calls = list(calls)
        self._index = 0
        self.final_text = final_text

    def next_turn(self, system: str, messages: Sequence[dict[str, Any]]) -> ModelTurn:
        if self._index >= len(self._calls):
            return ModelTurn(text=self.final_text, model=self.name)
        name, args = self._calls[self._index]
        self._index += 1
        return ModelTurn(calls=[{"id": f"local-s{self._index}", "name": name, "args": args}], model=self.name)

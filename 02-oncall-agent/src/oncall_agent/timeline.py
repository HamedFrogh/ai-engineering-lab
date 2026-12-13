"""Human-readable timeline of a run, from its events."""

from __future__ import annotations

import json
from typing import Any

from .agent import RunState


def _args(args: dict[str, Any]) -> str:
    return ", ".join(f"{k}={json.dumps(v)}" for k, v in args.items()) if args else ""


def render(state: RunState, width: int = 110) -> str:
    lines = [f"Run {state.id} · scenario {state.scenario_id} · model {state.model} · status {state.status}"]
    for e in state.events:
        kind = e["type"]
        step = f"[{e['step']:>2}]"
        if kind == "model_turn":
            text = e.get("text") or ""
            if text:
                lines.append(f"{step} thinks    {text[: width - 18]}")
        elif kind == "tool_call":
            flag = "" if e.get("ok", True) else "  (failed)"
            lines.append(f"{step} {e['risk']:<9} {e['tool']}({_args(e['args'])}){flag}")
        elif kind == "injection_flagged":
            lines.append(f"{step} guard     {e['items']} item(s) in {e['tool']} output look like prompt injection")
        elif kind == "guardrail_block":
            lines.append(f"{step} BLOCKED   {e['tool']} by {e['check']}: {e['reason']}")
        elif kind == "approval_requested":
            lines.append(f"{step} approval? {e['tool']}({_args(e['args'])})")
            for warning in e.get("warnings", []):
                lines.append(f"{'':>15}warning: {warning}")
        elif kind == "approval_decided":
            verdict = "approved" if e["approved"] else "declined"
            note = f" ({e['note']})" if e.get("note") else ""
            lines.append(f"{step} {verdict:<9} by {e['by']}{note}")
        elif kind == "budget_exceeded":
            lines.append(f"{step} STOPPED   {e['reason']}")
        elif kind == "error":
            lines.append(f"{step} ERROR     {e['message']}")
        elif kind == "report":
            lines.append(f"{step} report    root cause: {e['root_cause']} · escalate: {e['escalate']}")
            lines.append(f"{'':>15}{e['summary']}")
    if state.pending:
        lines.append(f"Waiting for approval: {state.pending['tool']}({_args(state.pending['args'])})")
    tokens = state.prompt_tokens + state.output_tokens
    lines.append(
        f"{state.steps} model turns · {state.tool_calls} tool calls · {tokens} tokens · "
        f"{state.elapsed_ms:.0f} ms in model and tools"
    )
    return "\n".join(lines)

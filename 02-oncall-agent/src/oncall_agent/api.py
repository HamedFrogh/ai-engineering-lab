"""REST API: start runs, inspect them, and approve or decline actions from anywhere.

Approvals are asynchronous: `POST /runs` returns as soon as the agent needs a human, and
`POST /runs/{id}/approval` resumes it. Set `ONCALL_APPROVER_TOKEN` to require an
`x-approver-token` header on approvals.
"""

from __future__ import annotations

import hmac
import threading
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from . import __version__
from .agent import Agent, ApprovalDecision, RunState, RunStore
from .config import Settings, make_model
from .environment import ScenarioError, list_scenarios
from .models import ModelError
from .timeline import render


class StartRun(BaseModel):
    scenario_id: str = Field(min_length=1, max_length=80)


class Approval(BaseModel):
    approve: bool
    note: str = Field("", max_length=500)


def summary(state: RunState) -> dict[str, Any]:
    return {
        "id": state.id,
        "scenario_id": state.scenario_id,
        "model": state.model,
        "status": state.status,
        "pending_approval": state.pending and {k: state.pending[k] for k in ("id", "tool", "args", "risk", "warnings")},
        "report": state.report,
        "steps": state.steps,
        "tool_calls": state.tool_calls,
        "tokens": state.prompt_tokens + state.output_tokens,
        "error": state.error,
        "created_at": state.created_at,
        "updated_at": state.updated_at,
    }


def create_app(settings: Settings | None = None, offline: bool = False) -> FastAPI:
    settings = settings or Settings.from_env()
    store = RunStore(settings.runs_dir)
    lock = threading.Lock()
    app = FastAPI(
        title="Oncall Agent",
        version=__version__,
        description="Incident-triage agent with human approval, guardrails and trajectory evals.",
    )

    def agent() -> Agent:
        return Agent(make_model(settings, offline), store=store, trace_path=settings.trace_path)

    def load(run_id: str) -> RunState:
        try:
            return store.load(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc.args[0])) from exc

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "model": make_model(settings, offline).name, "scenarios": len(list_scenarios())}

    @app.get("/scenarios")
    def scenarios() -> list[dict[str, Any]]:
        return list_scenarios()

    @app.post("/runs", status_code=201)
    def start(body: StartRun) -> dict[str, Any]:
        with lock:
            try:
                state = agent().start(body.scenario_id)
            except ScenarioError as exc:
                raise HTTPException(404, str(exc)) from exc
        if state.status == "failed":
            raise HTTPException(503, {"message": "The model is unavailable", "run": summary(state)})
        return summary(state)

    @app.get("/runs")
    def runs() -> list[dict[str, Any]]:
        return [summary(s) for s in store.list()]

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        state = load(run_id)
        return {**summary(state), "events": state.events}

    @app.get("/runs/{run_id}/timeline", response_class=PlainTextResponse)
    def timeline(run_id: str) -> str:
        return render(load(run_id))

    @app.post("/runs/{run_id}/approval")
    def approve(run_id: str, body: Approval, x_approver_token: str = Header("")) -> dict[str, Any]:
        if settings.approver_token and not hmac.compare_digest(x_approver_token, settings.approver_token):
            raise HTTPException(401, "A valid x-approver-token header is required to approve actions")
        with lock:
            state = load(run_id)
            if state.status != "waiting_approval":
                raise HTTPException(409, f"Run {run_id} is not waiting for approval (status: {state.status})")
            try:
                state = agent().decide(state, ApprovalDecision(body.approve, body.note, by="api"))
            except ModelError as exc:
                raise HTTPException(503, str(exc)) from exc
        return summary(state)

    return app

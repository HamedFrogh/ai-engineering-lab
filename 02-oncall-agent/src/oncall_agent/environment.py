"""A simulated production environment, loaded from a scenario file.

The agent never touches real infrastructure. Each scenario describes services, deploys, metrics
and logs at the moment an alert fires, plus which actions would actually fix the incident. Actions
the agent takes change the simulated state, so the evals can check whether the incident ended up
resolved, not just whether the agent said the right words.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENARIOS = PACKAGE_ROOT / "scenarios"
DEFAULT_RUNBOOK = PACKAGE_ROOT / "data" / "runbook.md"

METRIC_NAMES = ("error_rate_pct", "p95_latency_ms", "cpu_pct", "memory_pct", "requests_per_min")


class ScenarioError(ValueError):
    """A scenario file is missing or malformed."""


def list_scenarios(directory: Path = DEFAULT_SCENARIOS) -> list[dict[str, Any]]:
    scenarios = []
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text())
        scenarios.append({"id": data["id"], "title": data["title"], "severity": data["alert"]["severity"]})
    return scenarios


def load_scenario(scenario_id: str, directory: Path = DEFAULT_SCENARIOS) -> dict[str, Any]:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,80}", scenario_id):
        raise ScenarioError(f"Invalid scenario id: {scenario_id!r}")
    path = directory / f"{scenario_id}.json"
    if not path.exists():
        known = ", ".join(s["id"] for s in list_scenarios(directory))
        raise ScenarioError(f"Unknown scenario {scenario_id!r}. Known: {known}")
    data = json.loads(path.read_text())
    for key in ("id", "title", "alert", "services", "deploys", "metrics", "logs", "fixes", "expected"):
        if key not in data:
            raise ScenarioError(f"Scenario {scenario_id} is missing {key!r}")
    return data


def _runbook_sections(path: Path) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    title, lines = "", []
    for line in path.read_text().splitlines():
        if line.startswith("## "):
            if title:
                sections.append((title, "\n".join(lines).strip()))
            title, lines = line[3:].strip(), []
        elif title:
            lines.append(line)
    if title:
        sections.append((title, "\n".join(lines).strip()))
    return sections


_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "with", "after", "from"}


def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1}


@dataclass
class Environment:
    """Simulated services. `applied` records every change, so the state can be rebuilt exactly."""

    scenario: dict[str, Any]
    runbook_path: Path = DEFAULT_RUNBOOK
    applied: list[dict[str, Any]] = field(default_factory=list)
    status_updates: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.services = copy.deepcopy(self.scenario["services"])
        self.deploys = copy.deepcopy(self.scenario["deploys"])
        self.metrics = copy.deepcopy(self.scenario["metrics"])
        replay, self.applied = self.applied, []
        for change in replay:
            self.apply(change["tool"], change["args"])

    # Read-only views -------------------------------------------------------------------------

    def alerts(self) -> list[dict[str, Any]]:
        return [dict(self.scenario["alert"])]

    def service_names(self) -> list[str]:
        return sorted(self.services)

    def require_service(self, service: str) -> dict[str, Any]:
        if service not in self.services:
            raise KeyError(f"Unknown service {service!r}. Known services: {', '.join(self.service_names())}")
        return self.services[service]

    def status(self, service: str) -> dict[str, Any]:
        info = self.require_service(service)
        return {"service": service, **info}

    def logs(self, service: str, level: str | None, contains: str | None, limit: int) -> list[dict[str, Any]]:
        self.require_service(service)
        rows = self.scenario["logs"].get(service, [])
        if level:
            order = ["DEBUG", "INFO", "WARN", "ERROR"]
            floor = order.index(level.upper()) if level.upper() in order else 0
            rows = [r for r in rows if order.index(r["level"]) >= floor]
        if contains:
            rows = [r for r in rows if contains.lower() in r["msg"].lower()]
        rows = sorted(rows, key=lambda r: r["minutes_ago"])
        return rows[:limit]

    def metric_series(self, service: str) -> dict[str, Any]:
        self.require_service(service)
        return copy.deepcopy(self.metrics.get(service, {}))

    def deploy_history(self, service: str) -> list[dict[str, Any]]:
        self.require_service(service)
        return copy.deepcopy(self.deploys.get(service, []))

    def search_runbook(self, query: str, limit: int = 2) -> list[dict[str, str]]:
        wanted = _terms(query)
        scored = []
        for title, body in _runbook_sections(self.runbook_path):
            terms = _terms(title) | _terms(body)
            score = len(wanted & terms) + 2 * len(wanted & _terms(title))
            if score:
                scored.append((score, title, body))
        scored.sort(key=lambda s: -s[0])
        return [{"section": t, "text": b} for _, t, b in scored[:limit]]

    # Changes ---------------------------------------------------------------------------------

    def _is_fix(self, tool: str, args: dict[str, Any]) -> bool:
        for fix in self.scenario["fixes"]:
            if fix["tool"] != tool:
                continue
            want = fix["args"]
            if tool == "scale_service":
                if args.get("service") == want["service"] and int(args.get("replicas", 0)) >= want["replicas"]:
                    return True
            elif all(args.get(k) == v for k, v in want.items()):
                return True
        return False

    def _recover(self, service: str) -> None:
        self.services[service]["status"] = "healthy"
        series = self.metrics.get(service)
        if not series:
            return
        series["minutes"] = [*series["minutes"][1:], series["minutes"][-1] + 5]
        for name in METRIC_NAMES:
            if name in series:
                baseline = series[name][0]
                series[name] = [*series[name][1:], baseline]

    def apply(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """Apply a change. Returns what happened, as the tool result the agent sees."""
        self.applied.append({"tool": tool, "args": dict(args)})
        fixed = self._is_fix(tool, args)
        if tool == "post_status_update":
            self.status_updates.append(args["message"])
            return {"posted": True, "message": args["message"]}
        service = args["service"]
        info = self.require_service(service)
        if tool == "rollback_deploy":
            versions = [d["version"] for d in self.deploys.get(service, [])]
            if args["to_version"] not in versions:
                return {"ok": False, "error": f"{service} has no release {args['to_version']}"}
            info["version"] = args["to_version"]
        elif tool == "restart_service":
            pass
        elif tool == "scale_service":
            info["replicas"] = int(args["replicas"])
        if fixed:
            self._recover(service)
        return {"ok": True, **self.status(service)}

    @property
    def resolved(self) -> bool:
        service = self.scenario["expected"]["service"]
        return self.services[service]["status"] == "healthy"

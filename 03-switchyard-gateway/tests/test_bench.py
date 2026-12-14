from __future__ import annotations

from switchyard.bench import THRESHOLDS, Scenario, check, make_workload, render_markdown, run_bench, write_report


def test_workload_is_deterministic():
    a = make_workload(Scenario(requests=50), 0.0)
    b = make_workload(Scenario(requests=50), 0.0)
    assert [(i.tenant, i.text, i.route) for i in a] == [(i.tenant, i.text, i.route) for i in b]


def test_default_benchmark_passes_its_gate(tmp_path):
    report = run_bench()
    full = report["runs"][0]["metrics"]
    assert report["failed_checks"] == [], report["failed_checks"]
    assert full["fallbacks"] > 0 and full["circuit_openings"] > 0  # the outage really happened
    assert full["cache_normalized_hits"] > 0
    names = [r["name"] for r in report["runs"]]
    assert names[0] == "full" and len(names) == 5
    none = report["runs"][-1]["metrics"]
    assert none["availability"] < full["availability"] and none["cost_usd"] > full["cost_usd"]
    md, js = write_report(report, tmp_path)
    assert "Ablation" in md.read_text() and js.exists()
    assert "all checks passed" in render_markdown(report)


def test_check_reports_misses():
    metrics = {name: (0 if op == ">=" else 10**6) for name, (op, _) in THRESHOLDS.items()}
    assert len(check(metrics)) == len(THRESHOLDS)

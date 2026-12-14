"""Run the backtest, check it against quality gates, and write report.json and report.md."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"

GATES = {
    "point accuracy: global model MASE / seasonal naive MASE <= 0.80": lambda r: (
        r["point_mase"]["global_gbm_median"] / r["point_mase"]["seasonal_naive"] <= 0.80
    ),
    "distribution: global model WQL / seasonal naive WQL <= 0.60": lambda r: (
        r["wql"]["global_gbm"] / r["wql"]["seasonal_naive"] <= 0.60
    ),
    "calibration: conformal 95% interval covers 93-97% of test days": lambda r: (
        0.93 <= r["intervals"]["95"]["cqr"]["coverage"] <= 0.97
    ),
    "calibration: conformal 80% interval covers 77-83% of test days": lambda r: (
        0.77 <= r["intervals"]["80"]["cqr"]["coverage"] <= 0.83
    ),
    "drift: adaptive 80% interval covers 77-83% on series with a level shift": lambda r: (
        0.77 <= r["adaptive"]["aci"]["shifted"] <= 0.83
    ),
    "decision: ordering the critical-ratio quantile beats ordering the median": lambda r: (
        r["inventory"]["order_critical_quantile"] > r["inventory"]["order_median_forecast"]
    ),
    "decision: forecast-driven orders keep >= 0.15 more of the perfect-knowledge profit than naive orders": lambda r: (
        r["inventory"]["order_critical_quantile"] - r["inventory"]["order_seasonal_naive"] >= 0.15
    ),
}


def check(r: dict) -> list[tuple[str, bool]]:
    return [(name, bool(fn(r))) for name, fn in GATES.items()]


def markdown(r: dict) -> str:
    d, pm, iv, ad, inv = r["data"], r["point_mase"], r["intervals"], r["adaptive"], r["inventory"]
    out = [
        "# Tempo backtest report",
        "",
        f"{d['series']} store-product series, {d['days']} days ({d['zero_share']:.0%} of days with zero sales, "
        f"{d['series_with_level_shift']} series with a level shift in the last year). The model trained on "
        f"{d['train_rows']:,} rows from {d['train_origins']} weekly origins, was calibrated on "
        f"{d['calibration_origins']} later origins, and was tested on the last {d['test_origins']} weekly origins, "
        f"each forecasting 28 days ahead ({d['test_rows']:,} forecasts). Training took "
        f"{r['timing']['fit_seconds']:.0f} s on a CPU.",
        "",
        "## Point accuracy (MASE, lower is better; 1.0 = as good as last week's same-weekday on history)",
        "",
        "| Forecaster | MASE | Week 1 | Week 4 |",
        "|---|---|---|---|",
        f"| Seasonal naive (same weekday last week) | {pm['seasonal_naive']:.3f} | "
        f"{r['point_mase_by_week']['seasonal_naive'][0]:.3f} | {r['point_mase_by_week']['seasonal_naive'][3]:.3f} |",
        f"| Mean of the same weekday, last 4 weeks | {pm['seasonal_mean_4w']:.3f} | | |",
        f"| **Global gradient-boosted model (median)** | **{pm['global_gbm_median']:.3f}** | "
        f"{r['point_mase_by_week']['global_gbm_median'][0]:.3f} | "
        f"{r['point_mase_by_week']['global_gbm_median'][3]:.3f} |",
        "",
        f"Weighted quantile loss over 7 quantiles: **{r['wql']['global_gbm']:.3f}** for the model against "
        f"{r['wql']['seasonal_naive']:.3f} for the naive forecast used as every quantile.",
        "",
        "## Are the ranges honest? (coverage of the true sales, width in units of the series' level)",
        "",
        "| Interval | Target | Coverage | Width | Coverage after a level shift |",
        "|---|---|---|---|---|",
    ]
    for lv in ("80", "95"):
        x = iv[lv]
        out += [
            f"| Naive, from its own past errors | {x['target']:.0%} | {x['naive_residual']['coverage']:.1%} | "
            f"{x['naive_residual']['width']:.2f} | |",
            f"| Model quantiles, raw | {x['target']:.0%} | {x['quantile_model']['coverage']:.1%} | "
            f"{x['quantile_model']['width']:.2f} | {x['quantile_model']['coverage_shifted']:.1%} |",
            f"| **Model + conformal calibration** | {x['target']:.0%} | **{x['cqr']['coverage']:.1%}** | "
            f"{x['cqr']['width']:.2f} | {x['cqr']['coverage_shifted']:.1%} |",
        ]
    out += [
        "",
        f"Next-week 80% intervals walked forward one week at a time: a fixed conformal margin covers "
        f"{ad['static_cqr']['all']:.1%} overall and {ad['static_cqr']['shifted']:.1%} on level-shifted series; "
        f"adaptive conformal (each series widens after a miss, narrows after a hit) covers "
        f"**{ad['aci']['all']:.1%}** and **{ad['aci']['shifted']:.1%}**.",
        "",
        "## Does it make better orders? (share of the profit perfect knowledge of demand would earn)",
        "",
        "| Daily order rule | Profit kept |",
        "|---|---|",
        f"| Order what sold on the same weekday last week | {inv['order_seasonal_naive']:.1%} |",
        f"| Order the median forecast | {inv['order_median_forecast']:.1%} |",
        f"| **Order the critical-ratio quantile (price - cost) / price** | **{inv['order_critical_quantile']:.1%}** |",
        "",
        "## Gates",
        "",
    ]
    out += [f"- {'PASS' if ok else 'FAIL'}: {name}" for name, ok in check(r)]
    return "\n".join(out) + "\n"


def write(r: dict) -> None:
    ART.mkdir(exist_ok=True)
    (ART / "report.json").write_text(json.dumps(r, indent=2) + "\n")
    (ART / "report.md").write_text(markdown(r))


def load() -> dict:
    return json.loads((ART / "report.json").read_text())

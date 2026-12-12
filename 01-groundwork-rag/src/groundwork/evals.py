"""Evaluation harness: measures retrieval, grounding and refusals against a golden set.

Each golden case says which documents should answer the question, which facts the answer
must contain, and whether the documents can answer it at all. The harness reports:

- hit@k and MRR             did retrieval find the right document, and how high
- refusal accuracy          answers what it can, says "I don't know" when it can't
- fact recall               share of required facts present in the answer
- citation validity         every [n] points at a provided source, and answers cite something
- citation precision        cited sources come from the expected documents
- faithfulness              share of answer sentences supported by the cited text
                            (Gemini as judge when a key is set, a lexical check offline)

Results go to a Markdown report and a JSON file, and the run fails (exit code 1) when any
metric drops below its threshold, so a regression is caught in CI before it ships.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from .llm import GeminiClient, LLMError
from .rag import Answer, RagPipeline
from .text import split_sentences, strip_citations, tokenize

DEFAULT_THRESHOLDS = {
    "hit_rate": 0.85,
    "mrr": 0.7,
    "refusal_accuracy": 0.85,
    "fact_recall": 0.6,
    "citation_validity": 0.95,
    "faithfulness": 0.8,
}


@dataclass
class GoldenCase:
    id: str
    question: str
    answerable: bool = True
    expected_sources: list[str] = field(default_factory=list)
    must_include: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> GoldenCase:
        unknown = set(data) - {"id", "question", "answerable", "expected_sources", "must_include", "notes"}
        if unknown:
            raise ValueError(f"Unknown fields in golden case {data.get('id')}: {sorted(unknown)}")
        if not data.get("id") or not data.get("question"):
            raise ValueError("Every golden case needs an id and a question")
        return cls(
            id=str(data["id"]),
            question=data["question"],
            answerable=bool(data.get("answerable", True)),
            expected_sources=list(data.get("expected_sources", [])),
            must_include=list(data.get("must_include", [])),
        )


def load_golden(path: Path) -> list[GoldenCase]:
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            cases.append(GoldenCase.from_dict(json.loads(line)))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate case ids")
    return cases


# ---------- faithfulness judges ----------


class Judge(Protocol):
    name: str

    def faithfulness(self, answer: Answer) -> float: ...


def _cited_text(answer: Answer) -> str:
    cited = {c.chunk_id for c in answer.citations}
    chunks = [h.chunk.text for h in answer.sources if h.chunk.chunk_id in cited]
    return "\n".join(chunks)


class LexicalJudge:
    """Offline judge: a sentence counts as supported when most of its content words appear in
    the cited sources. Cheap and deterministic; it catches invented specifics (numbers, names)
    but not subtle contradictions, which is what the LLM judge is for."""

    name = "lexical"

    def __init__(self, min_support: float = 0.6) -> None:
        self.min_support = min_support

    def faithfulness(self, answer: Answer) -> float:
        if answer.refused:
            return 1.0
        source_terms = set(tokenize(_cited_text(answer)))
        sentences = [s for s in split_sentences(answer.answer) if tokenize(strip_citations(s))]
        if not sentences:
            return 0.0
        supported = 0
        for sentence in sentences:
            terms = set(tokenize(strip_citations(sentence)))
            if terms and len(terms & source_terms) / len(terms) >= self.min_support:
                supported += 1
        return supported / len(sentences)


JUDGE_SYSTEM = """You check whether an answer is supported by its sources.
Split the answer into its factual claims. A claim is supported only if the sources state it
or directly imply it. Reply with JSON only:
{"claims": <int>, "supported": <int>, "unsupported_claims": [<string>, ...]}"""


class GeminiJudge:
    name = "gemini"

    def __init__(self, client: GeminiClient, fallback: Judge | None = None) -> None:
        self.client = client
        self.fallback = fallback or LexicalJudge()
        self.notes: dict[str, list[str]] = {}

    def faithfulness(self, answer: Answer) -> float:
        if answer.refused:
            return 1.0
        sources = _cited_text(answer) or "(no sources were cited)"
        prompt = f"Sources:\n{sources}\n\nAnswer:\n{strip_citations(answer.answer)}"
        try:
            verdict, _ = self.client.generate_json(prompt, system=JUDGE_SYSTEM)
            claims = int(verdict.get("claims", 0))
            supported = int(verdict.get("supported", 0))
        except (LLMError, ValueError, TypeError):
            return self.fallback.faithfulness(answer)
        self.notes[answer.question] = [str(c) for c in verdict.get("unsupported_claims", [])][:5]
        return 1.0 if claims <= 0 else max(0.0, min(1.0, supported / claims))


# ---------- scoring ----------


@dataclass
class CaseResult:
    id: str
    question: str
    answerable: bool
    refused: bool
    answer: str
    retrieved: list[str]
    hit: bool | None
    reciprocal_rank: float | None
    refusal_correct: bool
    fact_recall: float | None
    citation_valid: bool | None
    citation_precision: float | None
    faithfulness: float | None
    latency_ms: float
    error: str | None = None


def _rank(retrieved: list[str], expected: list[str]) -> int | None:
    for position, doc in enumerate(retrieved, start=1):
        if doc in expected:
            return position
    return None


def score_case(case: GoldenCase, answer: Answer, judge: Judge) -> CaseResult:
    retrieved = [h.chunk.doc_id for h in answer.sources]
    hit = rr = None
    if case.answerable and case.expected_sources:
        rank = _rank(retrieved, case.expected_sources)
        hit = rank is not None
        rr = 1.0 / rank if rank else 0.0

    answered = not answer.refused
    recall = valid = precision = faith = None
    if case.answerable and answered:
        text = answer.answer.lower()
        if case.must_include:
            recall = sum(1 for f in case.must_include if f.lower() in text) / len(case.must_include)
        valid = bool(answer.citations) and not answer.invalid_citations
        if answer.citations and case.expected_sources:
            precision = sum(1 for c in answer.citations if c.doc_id in case.expected_sources) / len(
                answer.citations
            )
    if answered:
        faith = judge.faithfulness(answer)

    return CaseResult(
        id=case.id,
        question=case.question,
        answerable=case.answerable,
        refused=answer.refused,
        answer=answer.answer,
        retrieved=retrieved,
        hit=hit,
        reciprocal_rank=rr,
        refusal_correct=(answered == case.answerable),
        fact_recall=recall,
        citation_valid=valid,
        citation_precision=precision,
        faithfulness=faith,
        latency_ms=answer.latency_ms,
    )


def _mean(values: list) -> float | None:
    values = [float(v) for v in values if v is not None]
    return round(statistics.fmean(values), 3) if values else None


def aggregate(results: list[CaseResult]) -> dict:
    ok = [r for r in results if r.error is None]
    latencies = sorted(r.latency_ms for r in ok)
    p95 = latencies[min(len(latencies) - 1, round(0.95 * (len(latencies) - 1)))] if latencies else 0.0
    return {
        "cases": len(results),
        "errors": len(results) - len(ok),
        "hit_rate": _mean([r.hit for r in ok]),
        "mrr": _mean([r.reciprocal_rank for r in ok]),
        "refusal_accuracy": _mean([r.refusal_correct for r in ok]),
        "fact_recall": _mean([r.fact_recall for r in ok]),
        "citation_validity": _mean([r.citation_valid for r in ok]),
        "citation_precision": _mean([r.citation_precision for r in ok]),
        "faithfulness": _mean([r.faithfulness for r in ok]),
        "latency_p50_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "latency_p95_ms": round(p95, 1),
    }


def check_thresholds(metrics: dict, thresholds: dict) -> list[str]:
    failures = []
    for name, minimum in thresholds.items():
        value = metrics.get(name)
        if value is not None and value < minimum:
            failures.append(f"{name} {value:.3f} < {minimum:.3f}")
    if metrics.get("errors"):
        failures.append(f"{metrics['errors']} case(s) raised errors")
    return failures


@dataclass
class EvalRun:
    started_at: str
    generator: str
    judge: str
    metrics: dict
    thresholds: dict
    failures: list[str]
    results: list[CaseResult]

    @property
    def passed(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict:
        data = asdict(self)
        data["passed"] = self.passed
        return data


def run_eval(
    pipeline: RagPipeline,
    cases: list[GoldenCase],
    judge: Judge,
    thresholds: dict | None = None,
    progress: Callable[[int, int, CaseResult], None] | None = None,
) -> EvalRun:
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    results: list[CaseResult] = []
    for number, case in enumerate(cases, start=1):
        try:
            result = score_case(case, pipeline.ask(case.question), judge)
        except Exception as exc:
            result = CaseResult(
                id=case.id, question=case.question, answerable=case.answerable, refused=False, answer="",
                retrieved=[], hit=None, reciprocal_rank=None, refusal_correct=False, fact_recall=None,
                citation_valid=None, citation_precision=None, faithfulness=None, latency_ms=0.0,
                error=f"{type(exc).__name__}: {exc}",
            )  # fmt: skip
        results.append(result)
        if progress:
            progress(number, len(cases), result)
    metrics = aggregate(results)
    return EvalRun(
        started_at=datetime.now(UTC).isoformat(timespec="seconds"),
        generator=getattr(pipeline.generator, "model", None) or type(pipeline.generator).__name__,
        judge=judge.name,
        metrics=metrics,
        thresholds=thresholds,
        failures=check_thresholds(metrics, thresholds),
        results=results,
    )


# ---------- reporting ----------


def _fmt(value) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def render_markdown(run: EvalRun, baseline: dict | None = None) -> str:
    status = "PASSED" if run.passed else "FAILED"
    lines = [
        "# Groundwork evaluation report",
        "",
        f"- **Result:** {status}",
        f"- **Run at:** {run.started_at}",
        f"- **Answer model:** {run.generator}",
        f"- **Faithfulness judge:** {run.judge}",
        f"- **Cases:** {run.metrics['cases']} ({run.metrics['errors']} errors)",
        "",
        "## Metrics",
        "",
        "| Metric | Value | Threshold |" + (" Baseline | Change |" if baseline else ""),
        "|---|---|---|" + ("---|---|" if baseline else ""),
    ]
    base_metrics = (baseline or {}).get("metrics", {})
    for name in (
        "hit_rate", "mrr", "refusal_accuracy", "fact_recall", "citation_validity",
        "citation_precision", "faithfulness", "latency_p50_ms", "latency_p95_ms",
    ):  # fmt: skip
        value = run.metrics.get(name)
        row = f"| {name} | {_fmt(value)} | {_fmt(run.thresholds.get(name))} |"
        if baseline:
            old = base_metrics.get(name)
            delta = (value - old) if isinstance(value, float) and isinstance(old, float) else None
            row += f" {_fmt(old)} | {'–' if delta is None else f'{delta:+.2f}'} |"
        lines.append(row)

    if run.failures:
        lines += ["", "## Threshold failures", ""] + [f"- {f}" for f in run.failures]

    lines += [
        "",
        "## Cases",
        "",
        "| Case | Answerable | Refused | Hit | Facts | Cited ok | Faithful | ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in run.results:
        lines.append(
            f"| {r.id} | {_fmt(r.answerable)} | {_fmt(r.refused)} | {_fmt(r.hit)} | {_fmt(r.fact_recall)} "
            f"| {_fmt(r.citation_valid)} | {_fmt(r.faithfulness)} | {r.latency_ms:.0f} |"
        )

    problems = [
        r
        for r in run.results
        if r.error
        or not r.refusal_correct
        or r.hit is False
        or (r.fact_recall is not None and r.fact_recall < 1)
        or (r.faithfulness is not None and r.faithfulness < 1)
    ]
    if problems:
        lines += ["", "## Cases to look at", ""]
        for r in problems:
            lines.append(f"### {r.id}: {r.question}")
            if r.error:
                lines.append(f"- Error: `{r.error}`")
            lines.append(f"- Retrieved: {', '.join(dict.fromkeys(r.retrieved)) or 'nothing'}")
            answer = r.answer.replace("\n", " ")
            lines.append(f"- Answer: {answer[:400]}{'…' if len(answer) > 400 else ''}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_report(run: EvalRun, out_dir: Path, baseline_path: Path | None = None) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline = None
    if baseline_path and baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    md_path, json_path = out_dir / "eval-report.md", out_dir / "eval-report.json"
    md_path.write_text(render_markdown(run, baseline), encoding="utf-8")
    json_path.write_text(json.dumps(run.to_dict(), indent=2), encoding="utf-8")
    return md_path, json_path

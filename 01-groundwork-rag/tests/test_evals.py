import json

from groundwork.evals import (
    DEFAULT_THRESHOLDS,
    GoldenCase,
    LexicalJudge,
    load_golden,
    run_eval,
    write_report,
)
from groundwork.rag import Generation, RagPipeline

from .conftest import GOLDEN


class FixedGenerator:
    model = "fixed"

    def __init__(self, text):
        self.text = text

    def generate(self, question, hits):
        return Generation(text=self.text, model=self.model)


def test_golden_file_is_valid():
    cases = load_golden(GOLDEN)
    assert len(cases) >= 25
    assert any(not c.answerable for c in cases)
    assert all(c.expected_sources for c in cases if c.answerable)


def test_bundled_pipeline_passes_default_thresholds_offline(pipeline, tmp_path):
    """The CI quality gate: retrieval, refusals and grounding on the sample corpus."""
    run = run_eval(pipeline, load_golden(GOLDEN), LexicalJudge())
    assert run.passed, run.failures
    md, js = write_report(run, tmp_path)
    assert "PASSED" in md.read_text()
    assert json.loads(js.read_text())["passed"] is True


def test_hallucinating_generator_fails_faithfulness(sample_index):
    liar = RagPipeline(sample_index, FixedGenerator("Production access lasts 3 weeks on Mars [1]."))
    case = GoldenCase(
        "x", "How long does approved production access last?", True, ["access-and-security.md"], ["8 hours"]
    )
    run = run_eval(liar, [case], LexicalJudge())
    result = run.results[0]
    assert result.fact_recall == 0.0
    assert result.faithfulness < 1.0
    assert not run.passed


def test_answering_an_unanswerable_question_counts_against_refusal_accuracy(sample_index):
    pipe = RagPipeline(sample_index, FixedGenerator("Access lasts 8 hours [1]."), min_coverage=0.0)
    case = GoldenCase("u", "Which Kubernetes version do the production clusters run?", answerable=False)
    run = run_eval(pipe, [case], LexicalJudge())
    assert run.metrics["refusal_accuracy"] == 0.0
    assert any("refusal_accuracy" in f for f in run.failures)


def test_errors_are_reported_not_raised(sample_index):
    class Boom:
        model = "boom"

        def generate(self, question, hits):
            raise RuntimeError("kaput")

    run = run_eval(
        RagPipeline(sample_index, Boom()),
        [GoldenCase("e", "How long does production access last?")],
        LexicalJudge(),
    )
    assert run.results[0].error.startswith("RuntimeError")
    assert not run.passed


def test_baseline_comparison_shows_change(pipeline, tmp_path):
    cases = load_golden(GOLDEN)[:3]
    first = run_eval(pipeline, cases, LexicalJudge())
    _, baseline = write_report(first, tmp_path / "a")
    md, _ = write_report(run_eval(pipeline, cases, LexicalJudge()), tmp_path / "b", baseline)
    assert "| Baseline | Change |" in md.read_text()


def test_default_thresholds_cover_core_metrics():
    assert {"hit_rate", "refusal_accuracy", "faithfulness", "citation_validity"} <= set(DEFAULT_THRESHOLDS)

import json

import pytest

from groundwork.llm import LLMError
from groundwork.rag import REFUSAL, Generation, QuestionError, RagPipeline, is_refusal
from groundwork.tracing import Tracer, read_traces, summarize


class ScriptedGenerator:
    model = "scripted"

    def __init__(self, text="", error=None):
        self.text, self.error, self.calls = text, error, 0

    def generate(self, question, hits):
        self.calls += 1
        if self.error:
            raise self.error
        return Generation(text=self.text, model=self.model, prompt_tokens=100, output_tokens=20)


def test_answers_with_valid_citations(pipeline):
    answer = pipeline.ask("How long does approved production access last?")
    assert not answer.refused and answer.grounded
    assert "8 hours" in answer.answer
    assert answer.citations[0].doc_id == "access-and-security.md"


def test_refuses_early_without_calling_the_model(sample_index, tmp_path):
    generator = ScriptedGenerator("should not be used")
    pipe = RagPipeline(sample_index, generator, tracer=Tracer(tmp_path / "t.jsonl"))
    answer = pipe.ask("What is the capital of Australia?")
    assert answer.refused and answer.answer == REFUSAL
    assert generator.calls == 0


def test_invalid_citations_are_flagged(sample_index):
    pipe = RagPipeline(sample_index, ScriptedGenerator("Access lasts 8 hours [1]. Also [9]."))
    answer = pipe.ask("How long does approved production access last?")
    assert [c.number for c in answer.citations] == [1]
    assert answer.invalid_citations == [9]
    assert not answer.grounded


def test_uncited_answer_is_not_grounded(sample_index):
    answer = RagPipeline(sample_index, ScriptedGenerator("Eight hours.")).ask(
        "How long does approved production access last?"
    )
    assert not answer.refused and not answer.grounded


def test_model_refusal_is_normalised(sample_index):
    answer = RagPipeline(
        sample_index, ScriptedGenerator("I don't know based on the provided documents. [1]")
    ).ask("How long does approved production access last?")
    assert answer.refused and answer.citations == []


@pytest.mark.parametrize("text", [REFUSAL, "i don't know", "I do not know."])
def test_is_refusal(text):
    assert is_refusal(text)


def test_question_validation(pipeline):
    with pytest.raises(QuestionError):
        pipeline.ask("   ")
    with pytest.raises(QuestionError):
        pipeline.ask("x" * 2001)


def test_traces_record_outcomes_tokens_and_errors(sample_index, tmp_path):
    path = tmp_path / "traces.jsonl"
    ok = RagPipeline(sample_index, ScriptedGenerator("Access lasts 8 hours [1]."), tracer=Tracer(path))
    ok.ask("How long does approved production access last?")
    ok.ask("What is the capital of Australia?")
    broken = RagPipeline(sample_index, ScriptedGenerator(error=LLMError("down")), tracer=Tracer(path))
    with pytest.raises(LLMError):
        broken.ask("How long does approved production access last?")

    traces = read_traces(path)
    assert [t["outcome"] for t in traces] == ["answered", "refused", "error"]
    assert [s["name"] for s in traces[0]["spans"]] == ["retrieve", "generate", "verify"]
    stats = summarize(traces)
    assert stats["requests"] == 3 and stats["error_rate"] == round(1 / 3, 3)
    assert stats["tokens"]["prompt_total"] == 100  # the failed call reports no usage
    json.dumps(stats)  # serialisable for the API


def test_gemini_generator_sends_numbered_sources_and_rules(sample_index):
    import httpx

    from groundwork.llm import GeminiClient
    from groundwork.rag import GeminiGenerator

    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        body = {
            "candidates": [{"content": {"parts": [{"text": "Access expires after 8 hours [1]."}]}}],
            "usageMetadata": {"promptTokenCount": 321, "candidatesTokenCount": 9},
        }
        return httpx.Response(200, json=body)

    client = GeminiClient("k", ["gemini-test"], transport=httpx.MockTransport(handler))
    answer = RagPipeline(sample_index, GeminiGenerator(client)).ask(
        "How long does approved production access last?"
    )
    prompt = sent["contents"][0]["parts"][0]["text"]
    assert prompt.startswith("Sources:") and "[1] Source: access-and-security.md" in prompt
    assert "ONLY the numbered sources" in sent["systemInstruction"]["parts"][0]["text"]
    assert answer.model == "gemini-test" and answer.grounded and answer.citations[0].number == 1

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agenteval.evals import JudgeError, JudgeResponse, evaluate, llm_judge
from agenteval.evals.judge import AnthropicBackend, judge_cost


def _verdict(verdict, reasoning="looks right"):
    def backend(system, prompt, schema):
        backend.calls.append((system, prompt, schema))
        return {"reasoning": reasoning, "verdict": verdict}

    backend.calls = []
    return backend


def test_pass_fail_judge_scores_and_sees_input_reference_output(env_settings):
    backend = _verdict("pass")
    judge = llm_judge("Answer is the correct capital.", name="correct", backend=backend)
    result = evaluate(
        "capitals",
        data=[{"id": "fr", "input": "France?", "expected": "Paris"}],
        agent=lambda q: "Paris",
        evaluators=[judge],
    )
    score = result.results[0].score_for("correct")
    assert score.passed is True
    assert score.score == 1.0
    assert score.reason == "looks right"
    assert score.details["label"] == "pass"
    system, prompt, schema = backend.calls[0]
    assert "Answer is the correct capital." in system
    assert "<input>\nFrance?\n</input>" in prompt
    assert "<reference>\nParis\n</reference>" in prompt
    assert "<response>\nParis\n</response>" in prompt
    assert schema["required"] == ["reasoning", "verdict"]
    assert schema["additionalProperties"] is False
    config = result.experiment.config["evaluators"][0]
    assert config["kind"] == "llm_judge"
    assert config["rubric"] == "Answer is the correct capital."


def test_scale_judge_normalizes_and_applies_threshold():
    def backend(system, prompt, schema):
        assert schema["properties"]["score"] == {"type": "integer", "minimum": 1, "maximum": 5}
        return {"reasoning": "ok", "score": 3}

    judge = llm_judge("Helpful.", scale=(1, 5), backend=backend)
    assert judge.threshold == pytest.approx(1 + 4 * 2 / 3)
    from agenteval.evals.evaluators import EvalContext
    from agenteval.evals.suite import Task

    ctx = EvalContext(task=Task(id="t", input="q"), output="a", error=None, run=None, spans=[])
    score = judge.evaluate(ctx)
    assert score.score == 0.5
    assert score.passed is False
    assert score.details["label"] == 3
    assert llm_judge("x", scale=(1, 5), threshold=3, backend=backend).evaluate(ctx).passed


def test_bad_verdict_becomes_errored_score(env_settings):
    judge = llm_judge("r", backend=lambda s, p, sc: {"reasoning": "", "verdict": "maybe"})
    result = evaluate("bad", data=["q"], agent=lambda q: q, evaluators=[judge])
    score = result.results[0].score_for("judge")
    assert score.errored
    assert "maybe" in score.reason


def test_validation_of_arguments():
    with pytest.raises(ValueError, match="rubric"):
        llm_judge("  ", backend=_verdict("pass"))
    with pytest.raises(ValueError, match="scale"):
        llm_judge("r", scale=(5, 1), backend=_verdict("pass"))
    with pytest.raises(ValueError, match="include"):
        llm_judge("r", include=["input", "secrets"], backend=_verdict("pass"))


def test_long_fields_are_truncated_visibly():
    from agenteval.evals.evaluators import EvalContext
    from agenteval.evals.suite import Task

    judge = llm_judge("r", backend=_verdict("pass"))
    judge.max_chars = 10
    prompt = judge.prompt(
        EvalContext(task=Task(id="t", input="q"), output="x" * 50, error=None, run=None, spans=[])
    )
    assert "[... truncated 40 characters]" in prompt


def test_judge_cost_uses_price_table():
    assert judge_cost("claude-opus-5-5", 1_000_000, 100_000) == pytest.approx(4.0 + 2.0)
    assert judge_cost("unknown-model", 10, 10) is None
    assert judge_cost(None, 10, 10) is None


class _FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def _client(response):
    messages = _FakeMessages(response)
    return SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages)), messages


def _response(text, stop_reason="end_turn"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        model="claude-opus-5-5",
        usage=SimpleNamespace(
            input_tokens=100,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=50,
            output_tokens=20,
        ),
    )


def test_anthropic_backend_request_and_parsing():
    client, messages = _client(_response(json.dumps({"reasoning": "r", "verdict": "fail"})))
    backend = AnthropicBackend(client=client)
    reply = backend.complete("SYS", "PROMPT", {"type": "object"})
    assert reply == JudgeResponse(
        data={"reasoning": "r", "verdict": "fail"},
        model="claude-opus-5-5",
        input_tokens=150,
        output_tokens=20,
    )
    kw = messages.kwargs
    assert kw["model"] == "claude-opus-5-5"
    assert kw["output_config"]["format"] == {"type": "json_schema", "schema": {"type": "object"}}
    assert kw["output_config"]["effort"] == "medium"
    assert kw["fallbacks"] == "default"
    assert kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in kw
    assert "thinking" not in kw


def test_anthropic_backend_without_fallbacks_uses_plain_endpoint():
    client, messages = _client(_response('{"reasoning": "r", "verdict": "pass"}'))
    AnthropicBackend(client=client, fallbacks=False).complete("s", "p", {})
    assert "fallbacks" not in messages.kwargs
    assert "betas" not in messages.kwargs


@pytest.mark.parametrize(
    ("stop_reason", "message"), [("refusal", "refused"), ("max_tokens", "cut off")]
)
def test_anthropic_backend_unusable_replies_raise(stop_reason, message):
    client, _ = _client(_response("", stop_reason=stop_reason))
    with pytest.raises(JudgeError, match=message):
        AnthropicBackend(client=client).complete("s", "p", {})

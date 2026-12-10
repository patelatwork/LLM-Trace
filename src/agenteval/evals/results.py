"""Experiment results and their summaries (shared by live runs and stored experiments)."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from agenteval.evals import stats
from agenteval.tracing.schema import RunStatus


class ScoreRecord(BaseModel):
    evaluator: str
    evaluator_version: str = "1"
    score: float | None = None
    passed: bool | None = None
    reason: str | None = None
    judge_model: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    errored: bool = False


class TaskResult(BaseModel):
    """One agent run on one task (one repeat), with its scores."""

    task_id: str
    repeat: int = 0
    run_id: UUID
    status: RunStatus
    output: Any = None
    error: str | None = None
    latency_ms: float | None = None
    cost_usd: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    scores: list[ScoreRecord] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        """No agent error, no evaluator error, and no evaluator returned ``passed=False``."""
        if self.status is RunStatus.ERROR:
            return False
        return all(not s.errored and s.passed is not False for s in self.scores)

    def score_for(self, evaluator: str) -> ScoreRecord | None:
        return next((s for s in self.scores if s.evaluator == evaluator), None)


class EvaluatorSummary(BaseModel):
    name: str
    version: str
    n: int
    passed: int
    failed: int
    errored: int
    pass_rate: float | None
    ci_low: float | None
    ci_high: float | None
    mean_score: float | None


class ExperimentSummary(BaseModel):
    n_runs: int
    n_tasks: int
    n_agent_errors: int
    passed: int
    pass_rate: float | None
    ci_low: float | None
    ci_high: float | None
    evaluators: list[EvaluatorSummary]
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    total_cost_usd: float | None
    total_input_tokens: int | None
    total_output_tokens: int | None
    judge_cost_usd: float | None = None  # spent by LLM-judge evaluators, not the agent


class ExperimentRecord(BaseModel):
    experiment_id: UUID
    name: str
    created_at: datetime
    suite_name: str | None = None
    suite_version: str | None = None
    suite_hash: str | None = None
    git_sha: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)


class ExperimentResult(BaseModel):
    experiment: ExperimentRecord
    results: list[TaskResult]

    @property
    def summary(self) -> ExperimentSummary:
        return summarize(self.results)

    @property
    def pass_rate(self) -> float | None:
        return self.summary.pass_rate

    def failures(self) -> list[TaskResult]:
        return [r for r in self.results if not r.passed]


def summarize(results: list[TaskResult]) -> ExperimentSummary:
    n = len(results)
    passed = sum(r.passed for r in results)
    low, high = stats.wilson_interval(passed, n) if n else (None, None)
    latencies = [r.latency_ms for r in results if r.latency_ms is not None]
    costs = [r.cost_usd for r in results if r.cost_usd is not None]
    in_tokens = [r.input_tokens for r in results if r.input_tokens is not None]
    out_tokens = [r.output_tokens for r in results if r.output_tokens is not None]
    return ExperimentSummary(
        n_runs=n,
        n_tasks=len({r.task_id for r in results}),
        n_agent_errors=sum(r.status is RunStatus.ERROR for r in results),
        passed=passed,
        pass_rate=passed / n if n else None,
        ci_low=low,
        ci_high=high,
        evaluators=_evaluator_summaries(results),
        latency_p50_ms=stats.percentile(latencies, 50),
        latency_p95_ms=stats.percentile(latencies, 95),
        total_cost_usd=sum(costs) if costs else None,
        total_input_tokens=sum(in_tokens) if in_tokens else None,
        total_output_tokens=sum(out_tokens) if out_tokens else None,
        judge_cost_usd=_judge_cost(results),
    )


def _judge_cost(results: list[TaskResult]) -> float | None:
    costs = [
        float(s.details["judge_cost_usd"])
        for r in results
        for s in r.scores
        if isinstance(s.details.get("judge_cost_usd"), (int, float))
    ]
    return sum(costs) if costs else None


def _evaluator_summaries(results: list[TaskResult]) -> list[EvaluatorSummary]:
    grouped: dict[tuple[str, str], list[ScoreRecord]] = {}
    for result in results:
        for score in result.scores:
            grouped.setdefault((score.evaluator, score.evaluator_version), []).append(score)
    summaries = []
    for (name, version), scores in grouped.items():
        passed = sum(s.passed is True for s in scores)
        failed = sum(s.passed is False for s in scores)
        errored = sum(s.errored for s in scores)
        judged = passed + failed
        values = [s.score for s in scores if s.score is not None]
        low, high = stats.wilson_interval(passed, judged) if judged else (None, None)
        summaries.append(
            EvaluatorSummary(
                name=name,
                version=version,
                n=len(scores),
                passed=passed,
                failed=failed,
                errored=errored,
                pass_rate=passed / judged if judged else None,
                ci_low=low,
                ci_high=high,
                mean_score=stats.mean(values),
            )
        )
    return summaries

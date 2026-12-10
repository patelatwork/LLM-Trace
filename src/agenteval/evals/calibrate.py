"""How far to trust a judge: agreement between an evaluator and human labels."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agenteval.evals import stats

if TYPE_CHECKING:
    from uuid import UUID

    from agenteval.evals.results import ExperimentResult, ScoreRecord
    from agenteval.store.evals import LabelRecord

Label = str | int


@dataclass(frozen=True)
class Disagreement:
    task_id: str
    run_id: UUID
    labeler: str
    human: Label
    judge: Label
    judge_reason: str | None
    note: str | None


@dataclass
class Calibration:
    rubric: str
    scale: tuple[int, int] | None
    n: int  # (run, labeler) pairs with both a human label and a judge verdict
    agreement: float | None  # exact-match rate
    kappa: float | None
    kappa_ci: tuple[float, float] | None
    weighted: bool
    confusion: dict[tuple[Label, Label], int]  # (human, judge) -> count
    disagreements: list[Disagreement]
    labelers: list[str]
    unlabeled_runs: int
    human_kappa: float | None = None  # between the first two labelers, on shared runs
    human_pairs: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def interpretation(self) -> str:
        return stats.kappa_label(self.kappa)

    @property
    def categories(self) -> list[Label]:
        if self.scale is not None:
            return list(range(self.scale[0], self.scale[1] + 1))
        return ["pass", "fail"]


def evaluator_info(experiment: ExperimentResult, rubric: str) -> dict[str, Any] | None:
    for ev in experiment.experiment.config.get("evaluators", []):
        if isinstance(ev, dict) and ev.get("name") == rubric:
            return ev
    return None


def judge_rubrics(experiment: ExperimentResult) -> list[str]:
    return [
        str(ev["name"])
        for ev in experiment.experiment.config.get("evaluators", [])
        if isinstance(ev, dict) and ev.get("kind") == "llm_judge"
    ]


def scale_of(experiment: ExperimentResult, rubric: str) -> tuple[int, int] | None:
    info = evaluator_info(experiment, rubric) or {}
    scale = info.get("scale")
    if isinstance(scale, list) and len(scale) == 2:
        return (int(scale[0]), int(scale[1]))
    return None


def human_label(label: LabelRecord, scale: tuple[int, int] | None) -> Label | None:
    if scale is not None:
        return int(label.score) if label.score is not None else None
    if label.passed is None:
        return None
    return "pass" if label.passed else "fail"


def judge_label(score: ScoreRecord, scale: tuple[int, int] | None) -> Label | None:
    if score.errored:
        return None
    raw = score.details.get("label")
    if scale is not None:
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return int(raw)
        if score.score is not None:  # normalized score back onto the scale
            return round(scale[0] + score.score * (scale[1] - scale[0]))
        return None
    if raw in ("pass", "fail"):
        return str(raw)
    if score.passed is None:
        return None
    return "pass" if score.passed else "fail"


def calibrate(
    experiment: ExperimentResult, labels: list[LabelRecord], rubric: str, *, seed: int = 0
) -> Calibration:
    scale = scale_of(experiment, rubric)
    weighted = scale is not None and scale[1] - scale[0] >= 2
    by_run = {r.run_id: r for r in experiment.results}
    pairs: list[tuple[Label, Label]] = []
    disagreements: list[Disagreement] = []
    warnings: list[str] = []
    skipped_no_judge = 0
    for label in labels:
        result = by_run.get(label.run_id)
        human = human_label(label, scale)
        if result is None or human is None:
            continue
        score = result.score_for(rubric)
        judged = judge_label(score, scale) if score is not None else None
        if judged is None:
            skipped_no_judge += 1
            continue
        pairs.append((human, judged))
        if human != judged:
            disagreements.append(
                Disagreement(
                    task_id=result.task_id,
                    run_id=result.run_id,
                    labeler=label.labeler,
                    human=human,
                    judge=judged,
                    judge_reason=score.reason if score is not None else None,
                    note=label.note,
                )
            )
    if skipped_no_judge:
        warnings.append(f"{skipped_no_judge} label(s) skipped: the judge errored or did not run")
    humans = [h for h, _ in pairs]
    judges = [j for _, j in pairs]
    weights = "quadratic" if weighted else None
    kappa = stats.cohen_kappa(humans, judges, weights=weights) if pairs else None
    ci = (
        stats.kappa_interval(humans, judges, weights=weights, seed=seed)
        if len(pairs) >= 10
        else None
    )
    if 0 < len(pairs) < 30:
        warnings.append(
            f"only {len(pairs)} labeled run(s); kappa is imprecise below ~30 (aim for 50+)"
        )
    if pairs and kappa is None:
        warnings.append("kappa is undefined: every label (human and judge) is the same")
    labeled_runs = {lb.run_id for lb in labels}
    human_kappa, human_pairs = _inter_human(labels, scale, weights)
    disagreements.sort(key=lambda d: (d.task_id, d.labeler))
    return Calibration(
        rubric=rubric,
        scale=scale,
        n=len(pairs),
        agreement=sum(h == j for h, j in pairs) / len(pairs) if pairs else None,
        kappa=kappa,
        kappa_ci=ci,
        weighted=weighted,
        confusion=dict(Counter(pairs)),
        disagreements=disagreements,
        labelers=sorted({lb.labeler for lb in labels}),
        unlabeled_runs=sum(1 for r in experiment.results if r.run_id not in labeled_runs),
        human_kappa=human_kappa,
        human_pairs=human_pairs,
        warnings=warnings,
    )


def _inter_human(
    labels: list[LabelRecord], scale: tuple[int, int] | None, weights: str | None
) -> tuple[float | None, int]:
    by_labeler: dict[str, dict[UUID, Label]] = {}
    for lb in labels:
        value = human_label(lb, scale)
        if value is not None:
            by_labeler.setdefault(lb.labeler, {})[lb.run_id] = value
    names = sorted(by_labeler, key=lambda n: -len(by_labeler[n]))[:2]
    if len(names) < 2:
        return None, 0
    first, second = by_labeler[names[0]], by_labeler[names[1]]
    shared = sorted(set(first) & set(second), key=str)
    if not shared:
        return None, 0
    return (
        stats.cohen_kappa([first[r] for r in shared], [second[r] for r in shared], weights=weights),
        len(shared),
    )


def parse_label(text: str, scale: tuple[int, int] | None) -> tuple[bool | None, float | None]:
    """Parse a human label ('pass', 'fail', 'y', 'n', '1', '0', or a scale value)."""
    value = text.strip().lower()
    if scale is not None:
        try:
            number = int(value)
        except ValueError:
            raise ValueError(f"expected an integer {scale[0]}-{scale[1]}, got {text!r}") from None
        if not scale[0] <= number <= scale[1]:
            raise ValueError(f"{number} is outside the scale {scale[0]}-{scale[1]}")
        return None, float(number)
    if value in {"p", "pass", "y", "yes", "1", "true", "t", "ok", "good"}:
        return True, None
    if value in {"f", "fail", "n", "no", "0", "false", "bad"}:
        return False, None
    raise ValueError(f"expected pass/fail (p/f, y/n, 1/0), got {text!r}")

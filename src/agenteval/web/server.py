"""The agenteval web UI: a JSON API over the store, plus the built React app.

Start it with ``agenteval ui``. It binds to localhost by default and only answers
requests addressed to the host it serves, so another site open in your browser can't
read your traces.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agenteval import __version__
from agenteval.store.repositories import AmbiguousRunIdError, RunNotFoundError

if TYPE_CHECKING:
    from agenteval.config import Settings
    from agenteval.evals.calibrate import Calibration
    from agenteval.evals.compare import Comparison, GateResult
    from agenteval.evals.results import ExperimentResult
    from agenteval.evals.suite import Suite, Task
    from agenteval.store.evals import DatasetRecord, EvalRepository

STATIC_DIR = Path(__file__).parent / "static"
LOCAL_HOSTS = ["localhost", "127.0.0.1", "[::1]", "testserver"]
MAX_DATASET_CHARS = 64 * 1024 * 1024
PREVIEW_TASKS = 50


class LabelIn(BaseModel):
    run_id: UUID
    rubric: str = Field(min_length=1, max_length=100)
    labeler: str = Field(min_length=1, max_length=100)
    label: str = Field(min_length=1, max_length=20)  # pass/fail or a scale value
    note: str | None = Field(default=None, max_length=5000)


class DatasetIn(BaseModel):
    """A dataset file's text, sent by the import page (the browser reads the file)."""

    content: str = Field(max_length=MAX_DATASET_CHARS)
    filename: str = Field(default="data.jsonl", max_length=300)
    format: str | None = Field(default=None, pattern="^(jsonl|json|csv)$")
    name: str | None = Field(default=None, max_length=200)
    version: str | None = Field(default=None, max_length=64)
    description: str | None = Field(default=None, max_length=5000)
    input_key: str | None = Field(default=None, max_length=200)
    expected_key: str | None = Field(default=None, max_length=200)
    id_key: str | None = Field(default=None, max_length=200)


def create_app(
    settings: Settings | None = None,
    *,
    allowed_hosts: list[str] | None = None,
    static_dir: Path | None = STATIC_DIR,
) -> FastAPI:
    from agenteval.store.evals import open_eval_repository

    app = FastAPI(title="agenteval", version=__version__, docs_url="/api/docs", redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts or LOCAL_HOSTS)

    def repo() -> EvalRepository:
        return open_eval_repository(settings)

    def experiment(ref: str) -> ExperimentResult:
        r = repo()
        try:
            return r.get_experiment(r.resolve_experiment(ref))
        except AmbiguousRunIdError as exc:
            raise HTTPException(409, exc.args[0] if exc.args else "ambiguous id") from None
        except RunNotFoundError as exc:
            raise HTTPException(404, exc.args[0] if exc.args else "not found") from None

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__}

    @app.get("/api/experiments")
    def experiments(
        limit: int = Query(50, ge=1, le=500), name: str | None = None
    ) -> list[dict[str, Any]]:
        r = repo()
        records = r.list_experiments(limit=limit if name is None else 500)
        if name:
            records = [e for e in records if name.lower() in e.name.lower()][:limit]
        return [_experiment_head(r.get_experiment(e.experiment_id)) for e in records]

    @app.get("/api/experiments/{ref}")
    def experiment_detail(ref: str) -> dict[str, Any]:
        from agenteval.evals.calibrate import judge_rubrics

        result = experiment(ref)
        r = repo()
        payloads = r.runs.root_payloads([t.run_id for t in result.results])
        previous = r.previous_experiment(result.experiment.name, before=result.experiment)
        return {
            **_experiment_head(result),
            "previous_id": str(previous) if previous else None,
            "judges": judge_rubrics(result),
            "results": [
                {
                    **t.model_dump(mode="json"),
                    "passed": t.passed,
                    "input": payloads.get(t.run_id, (None, None))[0],
                }
                for t in result.results
            ],
        }

    @app.get("/api/compare")
    def compare_experiments(
        baseline: str,
        candidate: str,
        alpha: float = Query(0.05, gt=0, lt=1),
        max_drop: float = Query(0.0, ge=0, le=1),
    ) -> dict[str, Any]:
        from agenteval.evals.compare import ComparisonError, GatePolicy, compare, gate

        base, cand = experiment(baseline), experiment(candidate)
        try:
            result = gate(
                compare(base, cand, alpha=alpha), GatePolicy(alpha=alpha, max_drop=max_drop)
            )
        except ComparisonError as exc:
            raise HTTPException(422, str(exc)) from None
        return _comparison(result.comparison, result)

    @app.get("/api/runs")
    def runs(limit: int = Query(50, ge=1, le=500)) -> list[dict[str, Any]]:
        return [r.model_dump(mode="json") for r in repo().runs.list_runs(limit=limit)]

    @app.get("/api/runs/{ref}")
    def run_detail(ref: str) -> dict[str, Any]:
        r = repo()
        try:
            run_id = r.runs.resolve_id(ref)
            tree = r.runs.get_tree(run_id)
        except AmbiguousRunIdError as exc:
            raise HTTPException(409, exc.args[0] if exc.args else "ambiguous id") from None
        except RunNotFoundError as exc:
            raise HTTPException(404, exc.args[0] if exc.args else "not found") from None
        return {
            **tree.model_dump(mode="json"),
            "scores": [s.model_dump(mode="json") for s in r.scores_for_run(run_id)],
            "expected": r.task_expected(tree.run.task_id) if tree.run.task_id else None,
        }

    @app.get("/api/experiments/{ref}/labeling")
    def labeling(ref: str, rubric: str, labeler: str) -> dict[str, Any]:
        """Runs to label, blind: the judge's verdict is not included."""
        from agenteval.evals.calibrate import evaluator_info, scale_of

        result = experiment(ref)
        info = evaluator_info(result, rubric)
        if info is None:
            raise HTTPException(404, f"experiment has no evaluator {rubric!r}")
        r = repo()
        mine = {
            lb.run_id: lb
            for lb in r.labels_for(result.experiment.experiment_id, rubric)
            if lb.labeler == labeler
        }
        payloads = r.runs.root_payloads([t.run_id for t in result.results])
        runs_by_id = {t.run_id: t for t in result.results}
        task_uuids = _task_uuids(r, list(runs_by_id))
        expected = r.tasks_expected([u for u in task_uuids.values() if u is not None])
        scale = scale_of(result, rubric)
        items = []
        for t in result.results:
            label = mine.get(t.run_id)
            task_uuid = task_uuids.get(t.run_id)
            items.append(
                {
                    "run_id": str(t.run_id),
                    "task_id": t.task_id,
                    "repeat": t.repeat,
                    "input": payloads.get(t.run_id, (None, None))[0],
                    "expected": expected.get(task_uuid) if task_uuid else None,
                    "output": t.output,
                    "error": t.error,
                    "label": _label_text(label.passed, label.score) if label else None,
                    "note": label.note if label else None,
                }
            )
        return {
            "experiment_id": str(result.experiment.experiment_id),
            "name": result.experiment.name,
            "rubric": rubric,
            "rubric_text": info.get("rubric"),
            "scale": list(scale) if scale else None,
            "items": items,
        }

    @app.post("/api/labels", status_code=201)
    def save_label(body: LabelIn) -> dict[str, Any]:
        from agenteval.evals.calibrate import parse_label, scale_of
        from agenteval.store.evals import LabelRecord

        r = repo()
        exp_id = r.experiment_of_run(body.run_id)
        if exp_id is None:
            raise HTTPException(404, f"run {body.run_id} is not part of an experiment")
        result = r.get_experiment(exp_id)
        try:
            passed, score = parse_label(body.label, scale_of(result, body.rubric))
            r.save_label(
                LabelRecord(
                    run_id=body.run_id,
                    rubric=body.rubric,
                    labeler=body.labeler,
                    passed=passed,
                    score=score,
                    note=(body.note or "").strip() or None,
                )
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        except RunNotFoundError as exc:
            raise HTTPException(404, exc.args[0]) from None
        return {"ok": True, "label": _label_text(passed, score)}

    @app.get("/api/experiments/{ref}/calibration")
    def calibration(ref: str, rubric: str) -> dict[str, Any]:
        from agenteval.evals.calibrate import calibrate, evaluator_info

        result = experiment(ref)
        if evaluator_info(result, rubric) is None:
            raise HTTPException(404, f"experiment has no evaluator {rubric!r}")
        labels = repo().labels_for(result.experiment.experiment_id, rubric)
        return {
            **_calibration(calibrate(result, labels, rubric)),
            "experiment_id": str(result.experiment.experiment_id),
            "experiment_name": result.experiment.name,
        }

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        counts = repo().counts()
        return {
            "experiments": counts.experiments,
            "runs": counts.runs,
            "datasets": counts.datasets,
            "tasks": counts.tasks,
            "cost_usd": counts.cost_usd,
        }

    # -- datasets ----------------------------------------------------------------------

    @app.get("/api/datasets")
    def datasets() -> list[dict[str, Any]]:
        latest: dict[str, dict[str, Any]] = {}
        for record in repo().list_datasets():  # newest first
            entry = latest.get(record.name)
            if entry is None:
                latest[record.name] = entry = {**_dataset(record), "n_versions": 0}
                entry["n_experiments"] = 0
            entry["n_versions"] += 1
            entry["n_experiments"] += record.n_experiments
            used = record.last_used_at.isoformat() if record.last_used_at else None
            if used and (entry["last_used_at"] is None or used > entry["last_used_at"]):
                entry["last_used_at"] = used
        return list(latest.values())

    @app.post("/api/datasets/preview")
    def preview_dataset(body: DatasetIn) -> dict[str, Any]:
        suite, columns, fmt = _parse_dataset(body)
        r = repo()
        existing = None
        same = [d for d in r.list_datasets(suite.name) if d.suite_hash == suite.suite_hash]
        if same:
            existing = same[0].version
        return {
            "name": suite.name,
            "format": fmt,
            "columns": columns,
            "n_tasks": len(suite.tasks),
            "suite_hash": suite.suite_hash,
            "version": suite.resolved_version,
            "dataset_exists": bool(r.list_datasets(suite.name)),
            "identical_version": existing,
            "tasks": [_task(t) for t in suite.tasks[:PREVIEW_TASKS]],
        }

    @app.post("/api/datasets", status_code=201)
    def import_dataset(body: DatasetIn) -> dict[str, Any]:
        from agenteval.store.evals import SuiteVersionConflictError

        suite, _, _ = _parse_dataset(body)
        r = repo()
        known = {d.suite_id for d in r.list_datasets(suite.name)}
        try:
            suite_id = r.ensure_suite(suite)
        except SuiteVersionConflictError as exc:
            raise HTTPException(409, str(exc)) from None
        record = next(d for d in r.list_datasets(suite.name) if d.suite_id == suite_id)
        return {**_dataset(record), "created": suite_id not in known}

    @app.get("/api/datasets/{name}")
    def dataset_detail(name: str, version: str | None = None) -> dict[str, Any]:
        r = repo()
        versions = r.list_datasets(name)
        record = _pick_version(versions, name, version)
        return {
            **_dataset(record),
            "versions": [_dataset(v) for v in versions],
            "experiments": [
                _experiment_head(r.get_experiment(e.experiment_id))
                for e in r.experiments_on([v.suite_id for v in versions])[:50]
            ],
        }

    @app.get("/api/datasets/{name}/tasks")
    def dataset_tasks(
        name: str,
        version: str | None = None,
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=500),
        q: str | None = Query(None, max_length=500),
    ) -> dict[str, Any]:
        r = repo()
        record = _pick_version(r.list_datasets(name), name, version)
        total, tasks = r.dataset_tasks(record.suite_id, offset=offset, limit=limit, search=q)
        return {"total": total, "offset": offset, "tasks": [_task(t) for t in tasks]}

    @app.get("/api/datasets/{name}/export")
    def export_dataset(name: str, version: str | None = None) -> Response:
        import json

        r = repo()
        record = _pick_version(r.list_datasets(name), name, version)
        _, tasks = r.dataset_tasks(record.suite_id)
        lines = (json.dumps(_task(t), ensure_ascii=False) for t in tasks)
        filename = f"{_safe_filename(record.name)}-{_safe_filename(record.version)}.jsonl"
        return Response(
            "".join(line + "\n" for line in lines),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.delete("/api/datasets/{name}/versions/{version}")
    def delete_dataset(name: str, version: str) -> dict[str, Any]:
        from agenteval.store.evals import DatasetInUseError

        r = repo()
        record = _pick_version(r.list_datasets(name), name, version)
        try:
            r.delete_dataset(record.suite_id)
        except DatasetInUseError as exc:
            raise HTTPException(409, str(exc)) from None
        return {"ok": True, "remaining_versions": len(r.list_datasets(name))}

    @app.exception_handler(404)
    async def not_found(request: Any, exc: Any) -> Any:
        # Unknown non-API paths are client-side routes: serve the app.
        path = request.url.path
        index = static_dir / "index.html" if static_dir is not None else None
        if not path.startswith("/api/") and index is not None and index.is_file():
            return FileResponse(index)
        detail = getattr(exc, "detail", "not found")
        return JSONResponse({"detail": detail}, status_code=404)

    if static_dir is not None and (static_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
    else:

        @app.get("/", include_in_schema=False)
        def no_frontend() -> JSONResponse:
            return JSONResponse(
                {
                    "detail": "the web UI assets are missing from this install; the API is at "
                    "/api (docs at /api/docs). Build them with `npm run build` in web/."
                },
                status_code=503,
            )

    return app


# -- payloads ---------------------------------------------------------------------------


def _experiment_head(result: ExperimentResult) -> dict[str, Any]:
    exp = result.experiment
    return {
        "id": str(exp.experiment_id),
        "name": exp.name,
        "created_at": exp.created_at.isoformat(),
        "suite_name": exp.suite_name,
        "suite_version": exp.suite_version,
        "suite_hash": exp.suite_hash,
        "git_sha": exp.git_sha,
        "config": exp.config,
        "summary": result.summary.model_dump(mode="json"),
    }


def _comparison(comparison: Comparison, verdict: GateResult) -> dict[str, Any]:
    return {
        "baseline": _experiment_head(comparison.baseline),
        "candidate": _experiment_head(comparison.candidate),
        "n_paired": comparison.n_paired,
        "metrics": [
            {
                "name": m.name,
                "kind": m.kind,
                "direction": m.direction.value,
                "baseline": m.stat.baseline_mean,
                "candidate": m.stat.candidate_mean,
                "diff": m.stat.diff,
                "ci_low": m.stat.ci_low,
                "ci_high": m.stat.ci_high,
                "p_value": m.stat.p_value,
                "p_adjusted": m.p_adjusted,
                "diff_count": m.stat.diff_count,
                "relative_change": m.relative_change,
                "verdict": m.verdict.value,
            }
            for m in comparison.metrics
        ],
        "regressions": [asdict(t) for t in comparison.regressions],
        "fixes": [asdict(t) for t in comparison.fixes],
        "warnings": comparison.warnings,
        "gate": {"passed": verdict.passed, "failures": verdict.failures},
    }


def _calibration(cal: Calibration) -> dict[str, Any]:
    return {
        "rubric": cal.rubric,
        "scale": list(cal.scale) if cal.scale else None,
        "n": cal.n,
        "agreement": cal.agreement,
        "kappa": cal.kappa,
        "kappa_ci": list(cal.kappa_ci) if cal.kappa_ci else None,
        "weighted": cal.weighted,
        "interpretation": cal.interpretation,
        "human_kappa": cal.human_kappa,
        "human_pairs": cal.human_pairs,
        "labelers": cal.labelers,
        "unlabeled_runs": cal.unlabeled_runs,
        "categories": cal.categories,
        "confusion": [
            {"human": h, "judge": j, "count": n}
            for (h, j), n in sorted(cal.confusion.items(), key=str)
        ],
        "disagreements": [
            {
                "task_id": d.task_id,
                "run_id": str(d.run_id),
                "labeler": d.labeler,
                "human": d.human,
                "judge": d.judge,
                "judge_reason": d.judge_reason,
                "note": d.note,
            }
            for d in cal.disagreements
        ],
        "warnings": cal.warnings,
    }


def _parse_dataset(body: DatasetIn) -> tuple[Suite, list[str], str]:
    """The suite a dataset upload describes, the columns its records have, its format."""
    from pathlib import PurePath

    from agenteval.evals.suite import Suite, SuiteFormatError, format_of, parse_records

    try:
        fmt = body.format or format_of(body.filename)
        records = parse_records(body.content, fmt, source=body.filename)
        rows = records.get("tasks", []) if isinstance(records, dict) else records
        columns: list[str] = []
        for row in rows if isinstance(rows, list) else []:
            if isinstance(row, dict):
                columns.extend(k for k in row if k not in columns)
        name = (body.name or "").strip() or None
        suite = Suite.from_parsed(
            records,
            name=name,
            default_name=PurePath(body.filename).stem or "dataset",
            version=(body.version or "").strip() or None,
            description=(body.description or "").strip() or None,
            input_key=body.input_key or None,
            expected_key=body.expected_key or None,
            id_key=body.id_key or None,
        )
    except SuiteFormatError as exc:
        raise HTTPException(422, str(exc)) from None
    if not suite.tasks:
        raise HTTPException(422, "the file has no tasks")
    if any(c in suite.name for c in "/@\\"):
        raise HTTPException(422, "a dataset name can't contain '/', '\\' or '@'")
    return suite, columns, fmt


def _pick_version(versions: list[DatasetRecord], name: str, version: str | None) -> DatasetRecord:
    picked = [v for v in versions if version is None or v.version == version]
    if not picked:
        what = f"{name!r} version {version!r}" if version else repr(name)
        raise HTTPException(404, f"no dataset {what}")
    return picked[0]


def _dataset(record: DatasetRecord) -> dict[str, Any]:
    return {
        "name": record.name,
        "version": record.version,
        "suite_id": str(record.suite_id),
        "suite_hash": record.suite_hash,
        "description": record.description,
        "created_at": record.created_at.isoformat(),
        "n_tasks": record.n_tasks,
        "n_experiments": record.n_experiments,
        "last_used_at": record.last_used_at.isoformat() if record.last_used_at else None,
    }


def _task(task: Task) -> dict[str, Any]:
    out: dict[str, Any] = {"id": task.id, "input": task.input}
    if task.expected is not None:
        out["expected"] = task.expected
    if task.metadata:
        out["metadata"] = task.metadata
    return out


def _safe_filename(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)[:80] or "dataset"


def _label_text(passed: bool | None, score: float | None) -> str | None:
    if score is not None:
        return str(int(score))
    if passed is None:
        return None
    return "pass" if passed else "fail"


def _task_uuids(repo: EvalRepository, run_ids: list[UUID]) -> dict[UUID, UUID | None]:
    from sqlalchemy import select

    from agenteval.store.models import Run

    out: dict[UUID, UUID | None] = {}
    with repo.runs.sessions() as session:
        for start in range(0, len(run_ids), 500):
            chunk = run_ids[start : start + 500]
            for run_id, task_id in session.execute(
                select(Run.id, Run.task_id).where(Run.id.in_(chunk))
            ).all():
                out[run_id] = task_id
    return out

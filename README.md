# agenteval

Evaluation and observability for LLM agents: span-tree tracing, deterministic replay,
statistical regression gating, and mutation testing of the eval suite itself.

> Status: tracing, storage and the eval runner are done. See the roadmap below.

## Quickstart: your first eval in two minutes

```bash
uv sync
uv run agenteval init          # writes evals/eval_example.py and a small dataset
uv run agenteval run evals     # runs the agent on every task and scores it
uv run agenteval show latest   # opens the full trace of the last run
```

`run` prints a pass rate with a 95% confidence interval, a per-evaluator breakdown, and
every failing task with the reason it failed. Every run is traced, so a failure is one
`agenteval show <run>` away from the exact LLM calls and tool calls behind it.

(`python -m agenteval ...` works anywhere the `agenteval` command does.)

## Writing an eval

An eval is three things: data, the agent under test, and evaluators. Put it in any
`.py` file; `agenteval run` finds every `agenteval.Eval` defined there.

```python
# evals/eval_support.py
import agenteval
from agenteval.evals import contains, exact_match, max_cost, no_error, tool_called

from my_app.agent import answer  # your agent: any sync or async function


@agenteval.evaluator
def polite(output: str) -> bool:  # custom check: ask for the arguments you need
    return "sorry" not in output.lower()


support = agenteval.Eval(
    name="support",
    data="evals/data/support.jsonl",
    agent=answer,
    evaluators=[
        exact_match(key="category"),
        tool_called("search_kb"),
        no_error(),
        max_cost(usd=0.05),
        polite,
    ],
    repeats=3,  # run each task 3 times (LLMs are stochastic)
    concurrency=8,  # 8 tasks in parallel
    min_pass_rate=0.85,  # `agenteval run` exits 1 below this
)
```

**Data** can be a `.jsonl`, `.json` or `.csv` file, a list of dicts, or a `Suite`.
Each record has an `input` (also accepted: `question`, `prompt`, `query`) and an
optional `expected` (also: `answer`, `target`, `reference`); an `id` is optional but
recommended, and every other field becomes task metadata. When the input is a dict whose
keys match the agent's parameters it is passed as keyword arguments
(`{"question": ...}` calls `answer(question=...)`); otherwise it is passed as the one
positional argument.

**Built-in evaluators** (`agenteval.evals`):

| Evaluator | Passes when |
|---|---|
| `exact_match(key=None, normalize=True)` | output equals `expected` (case/whitespace-insensitive by default) |
| `contains(text=None)` | output contains `text`, or `expected` if no text is given |
| `regex(pattern)` | output matches the pattern |
| `valid_json(required_keys=())` | output is a JSON object/array with those keys |
| `numeric_close(rel_tol, abs_tol)` | output is a number close to `expected` |
| `no_error()` | the agent did not raise and no span recorded an error |
| `tool_called(name, min_times, max_times)` / `tool_not_called(name)` | the trace shows the right tool usage |
| `max_llm_calls(n)` | at most `n` LLM calls (catches loops) |
| `max_latency(ms)` / `max_cost(usd)` / `max_tokens(n)` | the run stayed within budget |

**Custom evaluators** are functions decorated with `@agenteval.evaluator` that take any of
`output`, `expected`, `input`, `metadata`, `task`, `error`, `run`, `spans` and `ctx`, and
return a `bool`, a number (pass at `threshold=`), a `(verdict, reason)` tuple, or a
`Score`. An evaluator that raises is recorded as errored; it does not stop the run.
Bump `version=` when you change an evaluator's logic so old and new scores stay apart.

From Python, `support.run(limit=10)` or `agenteval.evaluate(...)` returns an
`ExperimentResult` (`.summary`, `.results`, `.failures()`); pass `store=False` to skip the
database.

### In CI

```bash
uv run agenteval run evals --min-pass-rate 0.85   # exit code 1 if any eval is below
uv run agenteval run evals --json > results.json  # machine-readable results
```

## Tracing

Tracing works on its own too, outside any eval: every `agenteval.run()` block is stored
and can be opened with `agenteval show`.

```bash
uv run python examples/quickstart.py
uv run agenteval show latest --io
```

### Tracing your code

```python
import agenteval
from agenteval import ToolPolicy


@agenteval.tool(policy=ToolPolicy.READ_ONLY, hash_exclude=["request_id"])
def execute_sql(sql: str, request_id: str = "") -> list[tuple]: ...


@agenteval.trace
def plan(question: str) -> str: ...


with agenteval.run(name="demo", seed=0):
    plan("How many singers?")
```

### LangGraph (zero edits to the graph)

```python
from agenteval.tracing.langgraph import AgentevalCallbackHandler

with agenteval.run():
    graph.invoke(state, config={"callbacks": [AgentevalCallbackHandler()]})
```

## CLI

| Command | What it does |
|---|---|
| `agenteval init [DIR]` | Write a runnable example eval to start from |
| `agenteval run TARGET` | Run the evals in a file, a directory (`eval_*.py`, `*_eval.py`) or `module[:name]`. Options: `-e NAME`, `--limit`, `--repeats`, `-j/--concurrency`, `--min-pass-rate`, `--no-store`, `--json` |
| `agenteval experiments` | Recent experiments with their pass rates |
| `agenteval report [EXP]` | Summary and failures of an experiment (id, id prefix, name or `latest`) |
| `agenteval runs` | Recent individual runs |
| `agenteval show RUN [--io]` | One run's span tree, with inputs/outputs |
| `agenteval db upgrade` | Apply schema migrations |

## Configuration

| Variable | Default |
|---|---|
| `AGENTEVAL_DB_URL` | `sqlite:///.agenteval/agenteval.db` (any SQLAlchemy URL; Postgres supported) |
| `AGENTEVAL_BLOB_DIR` | `.agenteval/blobs` |
| `AGENTEVAL_INLINE_PAYLOAD_LIMIT` | `16384` bytes; larger span payloads go to the blob store |

## Development

```bash
uv sync
uv run pytest
uv run ruff check && uv run ruff format --check
uv run mypy
```

## Roadmap

1. Tracing, schema and migrations, `agenteval show` (done)
2. `agenteval run`, suites, deterministic and trajectory evaluators (done); Text-to-SQL
   agent on Spider as a worked example (pending)
3. Replay engine (frozen-tools / frozen-all / fork-at-step) and divergence tracking
4. Paired statistics, `compare`, `gate`, PR-comment GitHub Action
5. LLM judge, human labels, `calibrate` (Cohen's kappa)
6. Mutation harness: detection rate and false-positive rate
7. Web UI (FastAPI + React)
8. Docker compose and docs

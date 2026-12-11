# agenteval

Evaluation and observability for LLM agents: span-tree tracing, deterministic replay,
statistical regression gating, calibrated LLM judges, mutation testing of the eval suite
itself, and a web UI to browse it all, locally or as a shared team server.

> Status: all roadmap phases are done except the Spider text-to-SQL worked example.

## Quickstart: your first eval in two minutes

```bash
uv sync
uv run agenteval init          # writes evals/eval_example.py and a small dataset
uv run agenteval run evals     # runs the agent on every task and scores it
uv run agenteval show latest   # opens the full trace of the last run
uv run --extra ui agenteval ui # the same results in your browser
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
| `llm_judge(rubric, scale=None, threshold=None)` | a model grading against your rubric says so; see [LLM judges](#llm-judges) |

**Custom evaluators** are functions decorated with `@agenteval.evaluator` that take any of
`output`, `expected`, `input`, `metadata`, `task`, `error`, `run`, `spans` and `ctx`, and
return a `bool`, a number (pass at `threshold=`), a `(verdict, reason)` tuple, or a
`Score`. An evaluator that raises is recorded as errored; it does not stop the run.
Bump `version=` when you change an evaluator's logic so old and new scores stay apart.

### Datasets you import once

Instead of a file path, `data=` can name a dataset stored in the database:

```bash
agenteval datasets import tickets.csv --input-key question --expected-key category
# ...or drag the file into the web UI: Datasets > Import dataset
```

```python
support = agenteval.Eval(name="support", data="dataset:tickets", agent=answer, evaluators=[...])
```

`dataset:tickets` loads the newest version; `dataset:tickets@<version>` pins one.
Importing changed data adds a new version and keeps the old ones, so earlier experiments
still point at exactly what they ran on. Importing identical data changes nothing. The UI
previews the file before importing, lets you pick the input, expected and id columns, and
shows each dataset's items, versions and the experiments that used it. `agenteval
datasets list` and `agenteval datasets export NAME[@VERSION] -o file.jsonl` cover the
same from the command line. Datasets that evals load from files show up there too, after
their first run.

From Python, `support.run(limit=10)` or `agenteval.evaluate(...)` returns an
`ExperimentResult` (`.summary`, `.results`, `.failures()`); pass `store=False` to skip the
database.

## LLM judges

Open-ended answers ("is this reply helpful and accurate?") can't be checked with
`exact_match`. An LLM judge grades each output against a rubric you write:

```python
from agenteval.evals import llm_judge

support = agenteval.Eval(
    name="support",
    data="evals/data/tickets.jsonl",
    agent=answer,
    evaluators=[
        llm_judge(
            "The reply resolves the customer's issue, agrees with the reference answer "
            "on the facts, and does not invent policies or prices.",
            name="resolves",
        ),
    ],
)
```

The judge sees the task input, the reference (`expected`, when present) and the output.
It reasons first and returns its verdict through structured output, so there is no reply
to parse. Its reasoning becomes the score's reason in `report`. Use `scale=(1, 5)` for a
graded score (pass at `threshold=`, by default the top two-thirds), and
`include=[..., "tools"]` to show it the run's tool calls too. Judge spend is reported
separately from agent cost. Bump `version=` whenever you edit the rubric.

The default backend is Claude Opus 5.5 (`claude-opus-5-5`), with server-side refusal
fallbacks and the rubric prompt-cached across tasks:

```bash
pip install 'agenteval[anthropic]'
ant auth login        # or set ANTHROPIC_API_KEY
```

`llm_judge(..., model="claude-sonnet-5-5")` picks another Claude model. For any other
provider, pass `backend=fn`, where `fn(system, prompt, schema)` returns a dict matching
the JSON schema. A refusal, a truncated reply, or a verdict outside the schema becomes an
errored score. It is never counted as a pass or a fail.

### Calibrating a judge against humans

A judge is only worth gating on if it agrees with people. Label a sample of runs and
measure the agreement:

```bash
agenteval labels add latest                   # interactive and blind to the judge: p / f / skip, optional note
agenteval labels export latest -o labels.csv  # ...or label in a spreadsheet
agenteval labels import labels.csv --rubric resolves
agenteval calibrate latest                    # Cohen's kappa, confusion matrix, disagreements
agenteval calibrate latest --min-kappa 0.6    # exits 1 below the bar (for CI)
```

`calibrate` reports Cohen's kappa, which is agreement corrected for chance. Scales of
three or more points use quadratic weighting, so near-misses earn partial credit. It
also shows a bootstrap 95% CI and each disagreement with the judge's reasoning next to
the labeler's note, which makes it easy to fix the rubric. When two people labeled the
same runs, it also shows their agreement with each other, the realistic ceiling for any
judge. As a rule of thumb, a kappa above 0.6 ("substantial") is good enough to trust.
Label at least 30 runs, and 50 or more is better.

## Testing the eval suite: mutation testing

A suite that passes your agent tells you little until you know it would *fail* a broken
one. `agenteval mutate` breaks the agent on purpose, in the ways agents really fail, and
checks whether the suite notices:

```bash
agenteval mutate evals/
```

```
Mutation testing: prices
baseline         100.0% pass rate, 10/10 tasks passing
detection rate   87.5%  7/8 mutants caught
kill rate        87.5%  7/8 would fail the regression gate
false positives  0.0%   0/2 re-runs of the unchanged agent flipped a task

Gaps in the suite (1)
  hallucinate: invented claims go unnoticed: use exact_match, or an llm_judge whose
  rubric forbids claims not supported by the reference or the tools
```

| Mutant | Breaks the agent by |
|---|---|
| `empty_output`, `truncate`, `refuse` | returning nothing, half an answer, or a refusal |
| `wrong_numbers` | changing every number in the answer |
| `hallucinate` | appending an invented policy claim |
| `crash` | raising an exception |
| `tool_error:<tool>`, `tool_empty:<tool>` | making a tool fail, or return nothing (one pair per `@tool` the agent calls) |

Each mutant is scored against the baseline task by task. It is **killed** if the
regression gate would fail, **caught** if some passing tasks fail but too few for
significance, and **survived** if nothing changed. A survivor is a gap in the suite and
comes with a hint on what to add. A mutant that never changed anything (no numbers to
perturb, for example) is "not exercised" and is left out of the rates.

The **detection rate** is the share of mutants caught or killed. Mutants replay the
baseline's recorded tool and LLM calls (frozen-all), so each run is cheap, deterministic
and differs from the baseline only by the mutation. LLM judges still run on the mutated
output. The **false-positive rate** comes from `--null-runs N` (default 2) live re-runs
of the unchanged agent. It shows how often the same alarms fire when nothing is wrong,
and lists the flaky tasks.

Options:

- `-m 'tool_*'` picks mutants.
- `-b latest` reuses a stored run as the baseline.
- `--live` runs mutants without replay.
- `--min-detection 0.8` fails CI below the bar.
- `--json` and `--markdown FILE` give output for scripts and job summaries.

Mutant runs are not stored, so `--baseline previous` stays correct. Add domain-specific
mutants with `Eval(..., mutants=[...])`:

```python
from agenteval.evals import mutant


@mutant("wrong_currency", hint="currency is not checked")
def wrong_currency(output):
    """dollars become euros"""
    return output.replace("$", "EUR ")
```

## Web UI

```bash
pip install 'agenteval[ui]'
agenteval ui            # opens http://localhost:8765
```

A browser view of the same database the CLI uses:

- **Overview:** each eval's latest pass rate, its change since the previous run, and a
  trend line, plus the most recent experiments.
- **Datasets:** import test cases from a `.jsonl`, `.json` or `.csv` file (drag and drop
  or paste), map the columns, preview, and import. Browse and search each dataset's items,
  switch versions, export JSONL, and copy the snippet that runs an eval on it.
- **Experiments:** pass rates with confidence intervals, per-evaluator results, and
  every task's output and failure reason. Filter to failures. Tick two experiments to
  compare them.
- **Compare:** the paired comparison and gate verdict that `agenteval compare` prints.
  Each metric's change is plotted with its confidence interval, next to the regressed
  and fixed tasks, with links to the runs before and after.
- **Traces:** a timeline of every span (LLM calls, tools, steps), coloured by kind.
  Click a span for its input, output, tokens, cost and attributes.
- **Label and calibrate:** label runs for an LLM judge in the browser, without seeing
  the judge's verdict. Keys `P`/`F` (or `1`-`5` on a scale) and arrows to move. Then
  see the judge's kappa, confusion matrix and disagreements. Send each labeler a link
  ending in `?as=their-name`.

The server binds to localhost and only answers requests addressed to localhost. That
stops other websites open in your browser from reading your traces. `--host 0.0.0.0`
shares it on your network with **no authentication**, so do that only on a trusted
network.

## Catching regressions

A pass rate on its own can't tell you whether a change made the agent worse: LLM agents are
noisy and suites are small. `agenteval` compares two experiments **task by task**:
each task is paired with itself, so task difficulty cancels out and much smaller real
changes become detectable. You get a confidence interval and a p-value for every metric,
and the list of tasks that broke or got fixed.

```bash
agenteval run evals --baseline previous     # compare with this eval's last run here
agenteval compare <baseline> [<candidate>]  # ids, names, 'latest' or .json files
agenteval gate <baseline> [<candidate>]     # same, but exit 1 on a significant regression
```

```
metric       baseline  candidate     change          95% CI  p (adj.)  verdict
pass rate      100.0%      66.7%  -33.3 pts  [-50.0, -16.7]     0.014  REGRESSED
exact_match    100.0%      66.7%  -33.3 pts  [-50.0, -16.7]     0.014  REGRESSED
no_error       100.0%     100.0%   +0.0 pts    [+0.0, +0.0]     1.000  no sig. change
latency          90us       95us       +6%     [-10%, +23%]     0.553  no sig. change
```

The gate fails when the overall pass rate or any evaluator's pass rate is significantly
worse (p < `--alpha`, default 0.05) by more than `--max-drop` (absolute; default 0).
Latency and cost are gated only when you set `--max-latency-increase` /
`--max-cost-increase` (relative, e.g. `0.25`). How it works: per-task means over
repeats, a paired bootstrap confidence interval, and an exact (Monte Carlo above 16
changed tasks) sign-flip test, which equals McNemar's exact test for one repeat. The
p-values are Holm-adjusted across evaluators so that many evaluators don't cause
false alarms. Metrics where no task changed are left out of that correction. Everything
is seeded, so results are reproducible. Small suites can't show significance:
a two-sided test at 0.05 needs at least 6 tasks that changed outcome, and `compare`
warns when there are fewer.

### In CI

CI machines don't keep a database between jobs, so baselines travel as JSON files:

```bash
agenteval run evals -o baseline.json                       # on main
agenteval run evals --baseline baseline.json --markdown comment.md   # on a PR
```

`run` exits 1 if an eval is below its `min_pass_rate` or regressed against the baseline.
Inside GitHub Actions the result is also written to the job summary. An eval that has no
baseline yet is reported, not failed.
[`examples/ci/agenteval.yml`](examples/ci/agenteval.yml) is a complete workflow: it
stores the baseline from `main` as an artifact, gates every PR against it, and keeps one
up-to-date PR comment with the comparison.

## A shared server for your team

By default everything lives in `.agenteval/` on your machine. To see CI runs and
everyone's experiments in one place, run Postgres and the UI with Docker Compose:

```bash
git clone <this repo> && cd agenteval
echo "AGENTEVAL_DB_PASSWORD=$(openssl rand -hex 16)" > .env
docker compose up -d        # Postgres + migrations + UI at http://localhost:8765
```

Then point laptops and CI jobs at that database:

```bash
pip install 'agenteval[postgres]'
export AGENTEVAL_DB_URL=postgresql+psycopg://agenteval:<password>@<host>:5432/agenteval
agenteval run evals         # results show up in the shared UI
```

- With a server database, large span payloads are stored in the database too, so every
  client can open every trace (`AGENTEVAL_BLOB_STORE=auto`; see Configuration).
- A shared database is never migrated implicitly: after upgrading agenteval, run
  `agenteval db upgrade` once (Compose does this on start). Local SQLite databases from
  older versions are upgraded automatically.
- Both ports are bound to `127.0.0.1` on the host. The UI has no login: to share it
  beyond the machine, put it behind your VPN or an authenticating reverse proxy, and
  open the Postgres port only to your CI runners and team.
- The image alone also works with SQLite in a volume:
  `docker run -p 127.0.0.1:8765:8765 -v agenteval-data:/data agenteval`, or run any CLI
  command with `docker compose run --rm ui <command>`.

## Replay

Every traced run can be re-executed with the results of its tool and LLM calls served
from the recording. This isolates one part of the agent: change a prompt and replay
with the tools frozen, and any change in the score comes from the LLM alone, not from a
search index or database that moved underneath.

```bash
agenteval run evals --replay previous --baseline previous   # re-run the last experiment with
                                                            # tools frozen, then compare
agenteval replay <run> --mode frozen-all     # deterministic, free re-run of one run
agenteval replay <run> --list                # numbered tool/LLM steps of a run
agenteval replay <run> --mode fork --fork-at 3   # recorded up to step 3, live after
agenteval diff <run-a> <run-b>               # where two runs' calls diverge
```

| Mode | Served from the recording | Runs live |
|---|---|---|
| `frozen-tools` (default) | `@tool` calls | LLM calls |
| `frozen-all` | `@tool` calls and `@trace(kind=SpanKind.LLM)` calls | nothing that was recorded |
| `fork --fork-at N` | the first N tool/LLM calls | everything from step N on |

Calls are matched by tool name and a canonical hash of their arguments (minus
`hash_exclude` fields), so they don't have to happen in the same order. A call
replay has no recording for runs live if its tool is `READ_ONLY`. A `SIDE_EFFECTING`
tool with no recording **raises `ReplayMissError` instead of running**, so a replay never
sends a real email or writes to a database by accident. A call that raised when recorded
raises `RecordedError` again. Recorded outputs are converted back to the function's
return annotation (tuples, dataclasses, pydantic models) with pydantic. Outputs that had
no faithful JSON form, and tools with `capture_output=False`, run live.

To make your model calls replayable in `frozen-all`, put each one in a function
decorated with `@agenteval.trace(kind=SpanKind.LLM)`. Replay can only serve calls that
go through `@tool` or `@trace`. LangGraph's built-in chat-model and tool calls are traced
through callbacks, which can't replace a result, so wrap the function inside a LangChain
tool with `@agenteval.tool` to make it replayable.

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
| `agenteval run ... --baseline REF` | Also compare with a baseline (`previous`, a `.json` file, or an experiment) and gate; plus `-o results.json`, `--markdown FILE`, `--max-drop`, `--alpha`, `--max-cost-increase`, `--max-latency-increase` |
| `agenteval compare BASE [CAND]` | Paired comparison of two experiments: metrics, CIs, p-values, regressed/fixed tasks |
| `agenteval gate BASE [CAND]` | The same, exiting 1 on a significant regression (`--overall-only` to ignore per-evaluator drops) |
| `agenteval run ... --replay REF` | Re-run each task against its recorded run in experiment `REF` (`previous`, id or name); `--mode`, `--fork-at` |
| `agenteval replay RUN` | Re-run one recorded run (`--mode`, `--fork-at`, `--list`, `--agent file.py:name`) and report divergence |
| `agenteval diff RUN_A RUN_B` | Line up two runs' tool/LLM calls and show where they diverge |
| `agenteval labels add [EXP]` | Label runs by hand, blind to the judge (`--rubric`, `--labeler`, `--limit`, `--relabel`); `labels export -o FILE.csv` / `labels import FILE.csv` for spreadsheets |
| `agenteval calibrate [EXP]` | Agreement between an LLM judge and human labels: Cohen's kappa with CI, confusion matrix, disagreements; `--min-kappa`, `--json` |
| `agenteval mutate TARGET` | Mutation-test the suite: detection rate, false-positive rate, gaps (`-m PATTERN`, `--null-runs`, `-b EXP`, `--live`, `--min-detection`, `--list`, `--json`, `--markdown`) |
| `agenteval datasets import FILE` | Store a dataset (`--name`, `--version`, `--input-key`, `--expected-key`, `--id-key`); use it with `data="dataset:NAME"`. Also `datasets list`, `datasets export NAME[@VERSION] [-o FILE]` |
| `agenteval ui` | Web UI for datasets, experiments, comparisons, traces, labeling and calibration (`--port`, `--host`, `--no-open`; needs `agenteval[ui]`) |
| `agenteval experiments` | Recent experiments with their pass rates |
| `agenteval report [EXP] [--json]` | Summary and failures of an experiment (id, id prefix, name or `latest`); `--json` output works as a baseline file |
| `agenteval runs` | Recent individual runs |
| `agenteval show RUN [--io]` | One run's span tree, with inputs/outputs |
| `agenteval db upgrade` | Apply schema migrations |

## Configuration

All settings are environment variables:

| Variable | Default | |
|---|---|---|
| `AGENTEVAL_DB_URL` | `sqlite:///.agenteval/agenteval.db` | Any SQLAlchemy URL. Postgres: `postgresql+psycopg://user:pw@host/db` with `agenteval[postgres]` |
| `AGENTEVAL_BLOB_STORE` | `auto` | Where large span payloads go: `files` (`AGENTEVAL_BLOB_DIR`), `db` (a table in the database), or `auto`: files for SQLite, the database otherwise |
| `AGENTEVAL_BLOB_DIR` | `.agenteval/blobs` | Directory for `files` blob storage |
| `AGENTEVAL_INLINE_PAYLOAD_LIMIT` | `16384` | Span payloads larger than this many bytes go to blob storage |
| `ANTHROPIC_API_KEY` | | For `llm_judge` with the default Claude backend (`agenteval[anthropic]`) |

Optional extras: `ui` (web UI), `postgres` (Postgres driver), `anthropic` (Claude judge),
`langgraph` (LangGraph tracing).

## Development

```bash
uv sync
uv run pytest
uv run ruff check && uv run ruff format --check
uv run mypy
```

To run the tests against Postgres (as CI does), point them at an empty scratch
database. Its `public` schema is dropped before each test:

```bash
uv sync --extra postgres
AGENTEVAL_TEST_DB_URL=postgresql+psycopg://agenteval:agenteval@localhost:5432/agenteval_test uv run pytest
```

The web UI lives in `web/` (React, TypeScript, Vite). Its build is committed to
`src/agenteval/web/static`, so installing the package needs no Node:

```bash
cd web && npm ci
agenteval ui --no-open &   # the API on :8765
npm run dev                 # hot-reloading UI on :5173, proxying /api to :8765
npm run build               # rebuild src/agenteval/web/static; commit the result
```

## Roadmap

1. Tracing, schema and migrations, `agenteval show` (done)
2. `agenteval run`, suites, deterministic and trajectory evaluators (done); Text-to-SQL
   agent on Spider as a worked example (pending)
3. Replay engine (frozen-tools / frozen-all / fork-at-step) and divergence tracking (done)
4. Paired statistics, `compare`, `gate`, PR-comment GitHub Action (done)
5. LLM judge, human labels, `calibrate` (Cohen's kappa) (done)
6. Mutation harness: detection rate and false-positive rate (done)
7. Web UI (FastAPI + React) (done)
8. Docker Compose, Postgres-backed team server, and docs (done)

"""Files written by ``agenteval init``."""

from __future__ import annotations

from pathlib import Path

EVAL_FILE = '''\
"""Example eval. Run it with:  agenteval run {directory}

Replace `answer` with your real agent (any function: sync or async, LangGraph, OpenAI,
Anthropic...). Decorate the functions inside it with @agenteval.trace / @agenteval.tool
so every eval run records a full trace you can open with `agenteval show <run>`.
"""

from pathlib import Path

import agenteval
from agenteval import SpanKind, ToolPolicy
from agenteval.evals import contains, exact_match, max_latency, no_error, tool_called

CAPITALS = {{"france": "Paris", "japan": "Tokyo", "kenya": "Nairobi", "peru": "Lima"}}


@agenteval.tool(policy=ToolPolicy.READ_ONLY)
def lookup_capital(country: str) -> str | None:
    """A stand-in for a real tool (database, search API, ...)."""
    return CAPITALS.get(country.lower())


@agenteval.trace(kind=SpanKind.LLM)
def call_llm(prompt: str) -> str:
    """A stand-in for a model call. Being @trace(kind=LLM) makes it replayable
    (`agenteval replay <run> --mode frozen-all`). Record usage on the current span."""
    agenteval.current_span().record_llm(
        model="fake-model", input_tokens=25, output_tokens=2, cost_usd=0.00001
    )
    return prompt.rstrip("?").split()[-1]


@agenteval.trace(kind=SpanKind.AGENT_STEP)
def extract_country(question: str) -> str:
    return call_llm(question)


def answer(question: str) -> str:
    """The agent under test. It receives each task's `input`."""
    capital = lookup_capital(extract_country(question))
    return capital or "I don't know"


# A custom evaluator: ask for any of output, expected, input, metadata, spans, run, ctx.
@agenteval.evaluator
def concise(output: str) -> bool:
    return len(output.split()) <= 5


capitals = agenteval.Eval(
    name="capitals",
    data=Path(__file__).parent / "data" / "capitals.jsonl",
    agent=answer,
    evaluators=[
        exact_match(),                 # output == expected (ignoring case/whitespace)
        contains(),                    # output contains expected
        tool_called("lookup_capital"), # trajectory check over the recorded trace
        no_error(),
        max_latency(ms=2000),
        concise,
    ],
    min_pass_rate=0.7,  # `agenteval run` exits 1 below this: use it in CI
)
'''

DATA_FILE = """\
{"id": "fr", "input": {"question": "What is the capital of France?"}, "expected": "Paris"}
{"id": "jp", "input": {"question": "What is the capital of Japan?"}, "expected": "Tokyo"}
{"id": "ke", "input": {"question": "What is the capital of Kenya?"}, "expected": "Nairobi"}
{"id": "pe", "input": {"question": "What is the capital of Peru?"}, "expected": "Lima"}
{"id": "au", "input": {"question": "What is the capital of Australia?"}, "expected": "Canberra"}
"""


def write_example(directory: Path, *, force: bool = False) -> list[Path]:
    files = {
        directory / "eval_example.py": EVAL_FILE.format(directory=directory.as_posix()),
        directory / "data" / "capitals.jsonl": DATA_FILE,
    }
    if not force:
        for path in files:
            if path.exists():
                raise FileExistsError(str(path))
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return list(files)

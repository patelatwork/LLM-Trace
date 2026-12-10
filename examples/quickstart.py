"""Record a small traced run (no network, no API keys), then inspect it.

uv run python examples/quickstart.py
uv run agenteval show latest --io
"""

from __future__ import annotations

import agenteval
from agenteval import SpanKind, ToolPolicy


@agenteval.tool(policy=ToolPolicy.READ_ONLY)
def execute_sql(sql: str) -> list[tuple[int]]:
    return [(6,)]


@agenteval.trace("generate_sql", kind=SpanKind.AGENT_STEP)
def generate_sql(question: str) -> str:
    with agenteval.span("fake-llm", SpanKind.LLM) as llm:
        llm.set_input({"messages": [{"role": "user", "content": question}]})
        sql = "SELECT count(*) FROM singer"
        llm.set_output(sql)
        llm.record_llm(model="fake-model", input_tokens=42, output_tokens=9, temperature=0.0)
    return sql


@agenteval.trace("sql_agent", kind=SpanKind.CHAIN)
def answer(question: str) -> list[tuple[int]]:
    return execute_sql(generate_sql(question))


if __name__ == "__main__":
    with agenteval.run(name="quickstart", seed=0) as handle:
        print(answer("How many singers do we have?"))
    print(f"recorded run {handle.run_id}")

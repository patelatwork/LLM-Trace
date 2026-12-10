"""Span attribute names.

``gen_ai.*`` follow the OpenTelemetry GenAI semantic conventions; ``agenteval.*`` are ours.
Kept as constants (no runtime dependency on the OTel packages).
"""

from __future__ import annotations

# OpenTelemetry GenAI
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_REQUEST_TEMPERATURE = "gen_ai.request.temperature"
GEN_AI_REQUEST_TOP_P = "gen_ai.request.top_p"
GEN_AI_REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
GEN_AI_REQUEST_SEED = "gen_ai.request.seed"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"
GEN_AI_TOOL_CALL_ID = "gen_ai.tool.call.id"

# gen_ai.operation.name values
OP_CHAT = "chat"
OP_TEXT_COMPLETION = "text_completion"
OP_EXECUTE_TOOL = "execute_tool"

# OpenTelemetry exception event
EXCEPTION_EVENT = "exception"
EXCEPTION_TYPE = "exception.type"
EXCEPTION_MESSAGE = "exception.message"
EXCEPTION_STACKTRACE = "exception.stacktrace"

# agenteval-specific
AGENTEVAL_TOOL_POLICY = "agenteval.tool.policy"
AGENTEVAL_COST_USD = "agenteval.usage.cost_usd"
AGENTEVAL_LANGGRAPH_NODE = "agenteval.langgraph.node"
AGENTEVAL_LANGGRAPH_STEP = "agenteval.langgraph.step"
AGENTEVAL_HASH_ERROR_EVENT = "agenteval.input_hash_failed"
AGENTEVAL_REPLAY_SOURCE = "agenteval.replay.source"  # "recorded" or "live"
AGENTEVAL_REPLAY_STEP = "agenteval.replay.step"
AGENTEVAL_REPLAY_OF_SPAN = "agenteval.replay.of_span"
AGENTEVAL_MUTATION = "agenteval.mutation"  # name of the mutant that changed this call
AGENTEVAL_OUTPUT_CAPTURED = "agenteval.output_captured"  # False when capture_output=False

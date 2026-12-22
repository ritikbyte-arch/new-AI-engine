"""Records exactly what a model was sent and what it answered, one entry per model request."""

from dataclasses import dataclass
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings


def snapshot(messages: list[ModelMessage], parameters: ModelRequestParameters, reply: ModelResponse) -> dict[str, Any]:
    system = ""
    turns: list[dict[str, Any]] = []
    retried = False
    for message in messages:
        if isinstance(message, ModelRequest):
            system = message.instructions or system
            for part in message.parts:
                if isinstance(part, SystemPromptPart):
                    system = f"{system}\n{part.content}".strip()
                elif isinstance(part, UserPromptPart):
                    turns.append({"role": "user", "content": part.content if isinstance(part.content, str) else str(part.content)})
                elif isinstance(part, ToolReturnPart):
                    turns.append({"role": "tool", "name": part.tool_name, "id": part.tool_call_id, "content": part.model_response_str()})
                elif isinstance(part, RetryPromptPart):
                    retried = True
        elif isinstance(message, ModelResponse):
            calls = [{"id": p.tool_call_id, "name": p.tool_name, "arguments": p.args_as_dict()}
                     for p in message.parts if isinstance(p, ToolCallPart)]
            text = "".join(p.content for p in message.parts if isinstance(p, TextPart))
            turns.append({"role": "assistant", "content": text, **({"tool_calls": calls} if calls else {})})
    answer_calls = [{"id": p.tool_call_id, "name": p.tool_name, "arguments": p.args_as_dict()}
                    for p in reply.parts if isinstance(p, ToolCallPart)]
    return {
        "system": system,
        "messages": turns,
        "tools": [{"name": t.name, "description": t.description or "", "parameters": t.parameters_json_schema}
                  for t in parameters.function_tools],
        "answer": {"content": "".join(p.content for p in reply.parts if isinstance(p, TextPart)),
                   **({"tool_calls": answer_calls} if answer_calls else {})},
        "retried": retried,
        "usage": {"input": reply.usage.input_tokens, "output": reply.usage.output_tokens,
                  "cached": reply.usage.cache_read_tokens},
    }


@dataclass(init=False)
class RecordingModel(WrapperModel):
    log: list[dict[str, Any]]

    def __init__(self, wrapped: Model, log: list[dict[str, Any]]) -> None:
        super().__init__(wrapped)
        self.log = log

    async def request(
        self, messages: list[ModelMessage], model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters
    ) -> ModelResponse:
        reply = await self.wrapped.request(messages, model_settings, model_request_parameters)
        self.log.append(snapshot(messages, model_request_parameters, reply))
        return reply

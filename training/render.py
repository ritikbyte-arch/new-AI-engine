"""Turns a recorded request into the exact text Ollama's llama3.2 template builds, so training matches serving.

The template (from `ollama show llama3.2:3b --template`) shows the tool list only when the last message is the
user's, writes tool calls as {"name": ..., "parameters": ...} and tool results under the `ipython` header.
"""

import json
from typing import Any

HEAD = "<|start_header_id|>{}<|end_header_id|>"
EOT = "<|eot_id|>"
TOOL_INTRO = (
    "Given the following functions, please respond with a JSON for a function call with its proper arguments "
    'that best answers the given prompt.\n\nRespond in the format {"name": function name, "parameters": '
    "dictionary of argument name and its value}. Do not use variables.\n\n"
)
# what Ollama keeps of a property; checked against its own prompt token counts
_KEPT = ("type", "items", "description", "enum", "anyOf", "properties", "$ref", "default")


def dumps(value: Any) -> str:
    """Go's compact JSON: no spaces, non-ASCII kept, < > & escaped."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def _property(schema: dict[str, Any]) -> dict[str, Any]:
    kept: dict[str, Any] = {}
    for key in _KEPT:
        if key not in schema:
            continue
        value = schema[key]
        if key == "anyOf":
            value = [_property(v) for v in value]
        elif key == "items" and isinstance(value, dict):
            value = _property(value)
        elif key == "properties":
            value = {name: _property(v) for name, v in value.items()}
        kept[key] = value
    return kept


def tool_json(tool: dict[str, Any]) -> str:
    params = tool["parameters"]
    function = {
        "name": tool["name"],
        "description": tool["description"],
        "parameters": {
            "type": "object",
            **({"$defs": json.loads(json.dumps(params["$defs"], sort_keys=True))} if params.get("$defs") else {}),
            **({"required": params["required"]} if params.get("required") else {}),
            "properties": {name: _property(v) for name, v in params.get("properties", {}).items()},
        },
    }
    return dumps({"type": "function", "function": function})


def call_json(call: dict[str, Any]) -> str:
    return f'{{"name": "{call["name"]}", "parameters": {dumps(call["arguments"])}}}'


def render_prompt(system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    """Everything up to the point where the assistant starts writing."""
    out = HEAD.format("system") + "\n\nCutting Knowledge Date: December 2023\n\n" + system
    if tools:
        out += (
            "When you receive a tool call response, use the output to format an answer to the orginal user "
            "question.\n\nYou are a helpful assistant with tool calling capabilities."
        )
    out += EOT
    for index, message in enumerate(messages):
        last = index == len(messages) - 1
        role = message["role"]
        if role == "user":
            out += HEAD.format("user") + "\n\n"
            if tools and last:
                out += TOOL_INTRO + "".join(tool_json(t) + "\n" for t in tools) + "\n"
            out += message["content"] + EOT
        elif role == "assistant":
            out += HEAD.format("assistant") + "\n\n"
            out += "\n".join(call_json(c) for c in message["tool_calls"]) if message.get("tool_calls") else message["content"]
            out += EOT
        else:  # tool result
            out += HEAD.format("ipython") + "\n\n" + message["content"] + EOT
    return out + HEAD.format("assistant") + "\n\n"


def render_answer(answer: dict[str, Any]) -> str:
    calls = answer.get("tool_calls")
    return ("\n".join(call_json(c) for c in calls) if calls else answer["content"]) + EOT

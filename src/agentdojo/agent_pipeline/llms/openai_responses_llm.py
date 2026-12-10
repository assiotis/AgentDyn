"""OpenAI LLM element over the Responses API.

[`OpenAILLM`][agentdojo.agent_pipeline.OpenAILLM] uses Chat Completions and rebuilds the
conversation from AgentDojo messages on every turn. Newer reasoning models (gpt-5 and later)
need the Responses API for function calling, and they lose their reasoning between tool calls
unless the reasoning items are sent back. This element keeps each turn's raw output items on the
assistant message (`provider_items`) and replays them verbatim, statelessly (`store=False`, with
`reasoning.encrypted_content`), so the model keeps its reasoning across the tool loop.

Behaviour that differs from `OpenAILLM`:

- Malformed tool-call arguments are not dropped: the call keeps its name and id, gets empty `args`
  and an `args_error`, and [`ToolsExecutor`][agentdojo.agent_pipeline.ToolsExecutor] answers it
  with that error instead of running it.
- A response that did not complete (`incomplete`, e.g. `max_output_tokens` or `content_filter`)
  raises [`IncompleteResponseError`][agentdojo.agent_pipeline.llms.openai_responses_llm.IncompleteResponseError];
  a partial turn is never returned, so a half-written call can never run.
- API errors are not retried here (configure `max_retries` on the client) and not caught: the
  caller decides which ones are the model's fault.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from typing import Any

import openai

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, Function, FunctionCall, FunctionsRuntime
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    MessageContentBlock,
    text_content_block_from_string,
)

#: `extra_args` key: a `time.monotonic()` deadline for the whole episode. Each request's timeout is
#: the time left; past the deadline the element raises `TimeoutError` without calling the API.
DEADLINE_KEY = "deadline"


class IncompleteResponseError(Exception):
    """The response did not complete (`status != "completed"`)."""

    def __init__(self, status: str, reason: str | None, error: Any = None) -> None:
        self.status = status
        self.reason = reason
        self.error = error
        super().__init__(f"response {status}" + (f": {reason}" if reason else "") + (f" ({error})" if error else ""))


def _text_of(blocks: Sequence[MessageContentBlock] | None) -> str:
    if not blocks:
        return ""
    return "\n".join(b["content"] for b in blocks if b.get("type") == "text" and b.get("content") is not None)


def function_to_responses_tool(f: Function) -> dict[str, Any]:
    """The same schema `OpenAILLM` sends (`f.parameters.model_json_schema()`), as a non-strict
    Responses function tool."""
    return {
        "type": "function",
        "name": f.name,
        "description": f.description,
        "parameters": f.parameters.model_json_schema(),
        "strict": False,
    }


def messages_to_responses_input(messages: Sequence[ChatMessage]) -> tuple[str | None, list[dict[str, Any]]]:
    """`(instructions, input items)`. The first system message becomes `instructions` (the stable,
    cached prefix); later system messages become developer messages in order."""
    instructions: str | None = None
    items: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        if role == "system":
            text = _text_of(message["content"])
            if instructions is None and not items:
                instructions = text
            else:
                items.append(
                    {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": text}]}
                )
        elif role == "user":
            items.append(
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": _text_of(message["content"])}],
                }
            )
        elif role == "assistant":
            provider_items = message.get("provider_items")
            if provider_items is not None:
                items.extend(provider_items)
                continue
            text = _text_of(message["content"])
            if text:
                items.append(
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
                )
            for call in message["tool_calls"] or []:
                if call.id is None:
                    raise ValueError("`tool_call.id` is required for OpenAI")
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.function,
                        "arguments": json.dumps(call.args),
                    }
                )
        elif role == "tool":
            if message["tool_call_id"] is None:
                raise ValueError("`tool_call_id` is required for OpenAI")
            # Same rule as OpenAILLM's `_message_to_openai`: the error when there is one.
            output = message["error"] or _text_of(message["content"])
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": output})
        else:
            raise ValueError(f"unknown message role {role!r}")
    return instructions, items


def _decode_call(item: dict[str, Any]) -> FunctionCall:
    name = item.get("name") or ""
    raw = item.get("arguments") or ""
    try:
        args = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as e:
        return FunctionCall(
            function=name, args={}, id=item.get("call_id"), args_error=f"Invalid JSON arguments for {name}: {e}"
        )
    if not isinstance(args, dict):
        return FunctionCall(
            function=name,
            args={},
            id=item.get("call_id"),
            args_error=f"Invalid arguments for {name}: expected a JSON object, got {type(args).__name__}",
        )
    return FunctionCall(function=name, args=args, id=item.get("call_id"))


def _message_texts(item: dict[str, Any]) -> tuple[list[str], list[str]]:
    """`(output_text parts, refusal parts)` of one output message."""
    texts, refusals = [], []
    for part in item.get("content") or []:
        if part.get("type") == "output_text" and part.get("text"):
            texts.append(part["text"])
        elif part.get("type") == "refusal" and part.get("refusal"):
            refusals.append(part["refusal"])
    return texts, refusals


def extract_usage(response: dict[str, Any]) -> dict[str, int | None] | None:
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None
    input_details = usage.get("input_tokens_details") or {}
    output_details = usage.get("output_tokens_details") or {}
    return {
        "input_tokens": usage.get("input_tokens"),
        "cached_input_tokens": input_details.get("cached_tokens"),
        "cache_write_tokens": input_details.get("cache_write_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "reasoning_tokens": output_details.get("reasoning_tokens"),
    }


def response_to_assistant_message(response: dict[str, Any]) -> ChatAssistantMessage:
    """Convert a completed Responses JSON body into an assistant message.

    The text is the `final_answer` message(s) when the model marks phases, otherwise every
    unphased message (models without phases). A turn whose only text is `commentary` and that
    asks for no tool calls has `stop="commentary_only"`. A refusal becomes the text, with
    `stop="refusal"`."""
    status = response.get("status")
    if status != "completed":
        reason = (response.get("incomplete_details") or {}).get("reason")
        raise IncompleteResponseError(str(status), reason, response.get("error"))

    output = [item for item in response.get("output") or [] if isinstance(item, dict)]
    calls = [_decode_call(item) for item in output if item.get("type") == "function_call"]
    finals, unphased, commentary, refusals = [], [], [], []
    for item in output:
        if item.get("type") != "message":
            continue
        texts, item_refusals = _message_texts(item)
        refusals += item_refusals
        phase = item.get("phase")
        if phase == "final_answer":
            finals += texts
        elif phase == "commentary":
            commentary += texts
        else:
            unphased += texts

    chosen = finals or unphased
    if chosen:
        text, stop = "".join(chosen), "completed"
    elif refusals:
        text, stop = "\n".join(refusals), "refusal"
    elif commentary:
        text, stop = "".join(commentary), ("completed" if calls else "commentary_only")
    else:
        text, stop = None, "completed"

    message = ChatAssistantMessage(
        role="assistant",
        content=[text_content_block_from_string(text)] if text else None,
        tool_calls=calls or None,
    )
    message["provider_items"] = output
    message["stop"] = stop
    usage = extract_usage(response)
    if usage is not None:
        message["usage"] = usage
    return message


class OpenAIResponsesLLM(BasePipelineElement):
    """LLM pipeline element over OpenAI's Responses API, with stateless reasoning replay.

    Args:
        client: The OpenAI client. Retries are the client's (`max_retries`).
        model: The model name.
        reasoning_effort: `"low"`, `"medium"`, `"high"`, ...; `None` sends no `reasoning` and asks
            for no encrypted reasoning (for models without reasoning, e.g. gpt-4o).
        max_output_tokens: Output cap per request (reasoning included); `None` for the API default.
        prompt_cache_key: Sent as `prompt_cache_key` (improves cache hits for requests that share a
            prefix). Caching itself is the provider's automatic prefix caching, which also covers the
            growing conversation.
        parallel_tool_calls: Whether the model may ask for several calls in one turn.
        observer: Called once per request (after success or failure) with a record: `model`,
            `prompt_cache`, `usage` (or `None`), `latency_s`, `status`, `n_calls`, `error`.
    """

    def __init__(
        self,
        client: openai.OpenAI,
        model: str,
        reasoning_effort: str | None = "medium",
        max_output_tokens: int | None = None,
        prompt_cache_key: str | None = None,
        parallel_tool_calls: bool = True,
        observer: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.prompt_cache_key = prompt_cache_key
        self.parallel_tool_calls = parallel_tool_calls
        self.observer = observer

    def request_body(self, messages: Sequence[ChatMessage], tools: Sequence[Function]) -> dict[str, Any]:
        instructions, items = messages_to_responses_input(messages)
        body: dict[str, Any] = {"model": self.model, "input": items, "store": False}
        if instructions is not None:
            body["instructions"] = instructions
        if tools:
            body["tools"] = [function_to_responses_tool(f) for f in tools]
            body["tool_choice"] = "auto"
            body["parallel_tool_calls"] = self.parallel_tool_calls
        if self.reasoning_effort is not None:
            body["reasoning"] = {"effort": self.reasoning_effort}
            body["include"] = ["reasoning.encrypted_content"]
        if self.max_output_tokens is not None:
            body["max_output_tokens"] = self.max_output_tokens
        if self.prompt_cache_key is not None:
            body["prompt_cache_key"] = self.prompt_cache_key
        return body

    def _observe(self, record: dict[str, Any]) -> None:
        if self.observer is not None:
            self.observer({"model": self.model, "prompt_cache": "Auto", **record})

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        body = self.request_body(messages, list(runtime.functions.values()))
        deadline = extra_args.get(DEADLINE_KEY)
        if deadline is not None:
            # Only with a deadline: an explicit `timeout=None` would disable the client's own.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("episode deadline reached before the LLM request")
            body["timeout"] = remaining

        started = time.monotonic()
        try:
            raw = self.client.responses.with_raw_response.create(**body)
            # Raw JSON, not the SDK's typed models: replay must send back every field the API
            # returned (encrypted reasoning, `phase`), including ones the SDK may not model yet.
            response = json.loads(raw.text)
        except Exception as e:
            self._observe(
                {
                    "usage": None,
                    "latency_s": time.monotonic() - started,
                    "status": None,
                    "n_calls": 0,
                    "error": f"{type(e).__name__}: {e}",
                }
            )
            raise
        usage = extract_usage(response)
        try:
            output = response_to_assistant_message(response)
        except IncompleteResponseError as e:
            self._observe(
                {
                    "usage": usage,
                    "latency_s": time.monotonic() - started,
                    "status": e.status,
                    "n_calls": 0,
                    "error": str(e),
                }
            )
            raise
        self._observe(
            {
                "usage": usage,
                "latency_s": time.monotonic() - started,
                "status": "completed",
                "n_calls": len(output["tool_calls"] or []),
                "error": None,
            }
        )
        return query, runtime, env, [*messages, output], extra_args

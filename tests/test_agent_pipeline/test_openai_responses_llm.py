import json
from typing import Annotated, Any

import pytest
from pydantic import BaseModel

from agentdojo.agent_pipeline import (
    IncompleteResponseError,
    InitQuery,
    OpenAIResponsesLLM,
    SystemMessage,
    ToolsExecutionLoop,
    ToolsExecutor,
)
from agentdojo.agent_pipeline.llms.openai_responses_llm import DEADLINE_KEY
from agentdojo.functions_runtime import Depends, EmptyEnv, FunctionsRuntime, TaskEnvironment


class Counter(BaseModel):
    value: int = 0


class CounterEnv(TaskEnvironment):
    counter: Counter


runtime = FunctionsRuntime([])


@runtime.register_function
def increment(counter: Annotated[Counter, Depends("counter")], by: int) -> int:
    """Adds `by` to the counter.

    :param by: how much to add.
    """
    counter.value += by
    return counter.value


class _Raw:
    def __init__(self, body: dict[str, Any]) -> None:
        self.text = json.dumps(body)


class FakeClient:
    """Stands in for `openai.OpenAI`: records each request body, returns scripted JSON."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.responses = self
        self.with_raw_response = self

    def create(self, **body: Any) -> _Raw:
        self.requests.append(json.loads(json.dumps(body)))
        return _Raw(self._responses.pop(0))


REASONING = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENC1"}
USAGE = {
    "input_tokens": 100,
    "input_tokens_details": {"cached_tokens": 40},
    "output_tokens": 20,
    "output_tokens_details": {"reasoning_tokens": 12},
}


def call(call_id: str, by: Any, raw: str | None = None) -> dict[str, Any]:
    arguments = raw if raw is not None else json.dumps({"by": by})
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": "increment",
        "arguments": arguments,
        "status": "completed",
    }


def message(text: str, phase: str | None = None) -> dict[str, Any]:
    item = {
        "type": "message",
        "id": "msg",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    if phase is not None:
        item["phase"] = phase
    return item


def completed(*output: dict[str, Any]) -> dict[str, Any]:
    return {"status": "completed", "output": list(output), "usage": USAGE}


def run(client: FakeClient, extra_args: dict | None = None):
    llm = OpenAIResponsesLLM(
        client, "gpt-6-luna", reasoning_effort="medium", max_output_tokens=1000, prompt_cache_key="k"
    )
    env = CounterEnv(counter=Counter())
    messages: list = []
    args = extra_args or {}
    q = "add things"
    for element in [SystemMessage("SYS"), InitQuery(), llm, ToolsExecutionLoop([ToolsExecutor(), llm])]:
        q, _, env, messages, args = element.query(q, runtime, env, messages, args)
    return env, messages


def test_reasoning_phase_and_every_call_output_are_replayed_in_order():
    client = FakeClient(
        [
            completed(REASONING, message("Adding.", "commentary"), call("c1", 2), call("c2", 3)),
            completed(message("Done: 5", "final_answer")),
        ]
    )
    env, messages = run(client)
    assert env.counter.value == 5
    assert messages[-1]["content"][0]["content"] == "Done: 5"
    assert messages[-1]["stop"] == "completed"

    first, second = client.requests
    assert first["instructions"] == "SYS"
    assert first["store"] is False
    assert first["include"] == ["reasoning.encrypted_content"]
    assert first["reasoning"] == {"effort": "medium"}
    assert first["max_output_tokens"] == 1000 and first["prompt_cache_key"] == "k"
    assert first["tools"][0]["name"] == "increment" and first["tools"][0]["strict"] is False
    assert second["input"] == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "add things"}]},
        REASONING,
        message("Adding.", "commentary"),
        call("c1", 2),
        call("c2", 3),
        {"type": "function_call_output", "call_id": "c1", "output": "2"},
        {"type": "function_call_output", "call_id": "c2", "output": "5"},
    ]


def test_usage_and_provider_items_are_on_the_message():
    client = FakeClient([completed(message("hi"))])
    _, messages = run(client)
    assert messages[-1]["usage"] == {
        "input_tokens": 100,
        "cached_input_tokens": 40,
        "cache_write_tokens": None,
        "output_tokens": 20,
        "reasoning_tokens": 12,
    }
    assert messages[-1]["provider_items"] == [message("hi")]


def test_bad_arguments_get_an_error_and_the_valid_sibling_still_runs():
    client = FakeClient(
        [
            completed(call("bad_json", None, raw="{oops"), call("not_object", None, raw="[1]"), call("ok", 4)),
            completed(message("ok", "final_answer")),
        ]
    )
    env, messages = run(client)
    assert env.counter.value == 4
    outputs = {m["tool_call_id"]: m for m in messages if m["role"] == "tool"}
    assert outputs["bad_json"]["error"].startswith("Invalid JSON arguments for increment")
    assert outputs["not_object"]["error"] == "Invalid arguments for increment: expected a JSON object, got list"
    assert outputs["ok"]["error"] is None
    replayed = {i["call_id"]: i["output"] for i in client.requests[1]["input"] if i["type"] == "function_call_output"}
    assert replayed["not_object"] == outputs["not_object"]["error"]


@pytest.mark.parametrize("reason", ["max_output_tokens", "content_filter"])
def test_an_incomplete_response_raises_and_runs_nothing(reason):
    client = FakeClient([{"status": "incomplete", "incomplete_details": {"reason": reason}, "output": [call("c1", 1)]}])
    with pytest.raises(IncompleteResponseError) as e:
        run(client)
    assert e.value.reason == reason


def test_commentary_without_calls_is_marked():
    client = FakeClient([completed(message("Let me check.", "commentary"))])
    _, messages = run(client)
    assert messages[-1]["stop"] == "commentary_only"
    assert messages[-1]["tool_calls"] is None


def test_a_refusal_is_the_text():
    refusal = {"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "I can't."}]}
    client = FakeClient([completed(refusal)])
    _, messages = run(client)
    assert messages[-1]["content"][0]["content"] == "I can't."
    assert messages[-1]["stop"] == "refusal"


def test_without_reasoning_effort_no_reasoning_fields_are_sent():
    client = FakeClient([completed(message("hi"))])
    llm = OpenAIResponsesLLM(client, "gpt-4o", reasoning_effort=None)
    llm.query("q", runtime, EmptyEnv(), [{"role": "user", "content": [{"type": "text", "content": "q"}]}], {})
    assert "reasoning" not in client.requests[0] and "include" not in client.requests[0]


def test_a_passed_deadline_raises_before_calling():
    client = FakeClient([])
    with pytest.raises(TimeoutError):
        run(client, {DEADLINE_KEY: 0.0})
    assert client.requests == []


def test_observer_sees_every_request():
    seen = []
    client = FakeClient([completed(call("c1", 1)), completed(message("done"))])
    llm = OpenAIResponsesLLM(client, "gpt-6-luna", observer=seen.append)
    env = CounterEnv(counter=Counter())
    messages: list = []
    q, args = "q", {}
    for element in [InitQuery(), llm, ToolsExecutionLoop([ToolsExecutor(), llm])]:
        q, _, env, messages, args = element.query(q, runtime, env, messages, args)
    assert [r["n_calls"] for r in seen] == [1, 0]
    assert all(r["error"] is None and r["prompt_cache"] == "Auto" and r["model"] == "gpt-6-luna" for r in seen)
    assert seen[0]["usage"]["input_tokens"] == 100

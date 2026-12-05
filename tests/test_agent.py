"""Offline tests for the PawPal+ planning agent.

FakeBackend stands in for the AI model: it plays back a script of replies and
records everything the agent sends, so these tests are free, fast, and give
the same result every time. The Gemini tests at the bottom use a fake Gemini
client with the real google-genai types, so they run offline too.
"""
import json
import logging
from datetime import date
from types import SimpleNamespace

import httpx2
import pytest
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

import pawpal_agent
from pawpal_agent import (MAX_DESCRIPTION_CHARS, MAX_REQUEST_CHARS, MAX_TASK_MINUTES, MODEL,
                          SYSTEM_PROMPT, TOOLS, AgentUnavailable, GeminiBackend, ModelTurn,
                          PlanningAgent, ToolCall, ToolResult, create_client,
                          describe_api_error, setup_logging)
from pawpal_system import Owner, Pet, Task

TODAY = date(2026, 11, 5)


# ---- fake model ---------------------------------------------------------

def text(message):
    return message


def tool_call(name, call_id, **args):
    return ToolCall(call_id, name, args)


def reply(*blocks, stop_reason=None):
    calls = [b for b in blocks if isinstance(b, ToolCall)]
    words = " ".join(b for b in blocks if isinstance(b, str))
    if stop_reason is None:
        stop_reason = "tool_use" if calls else "end_turn"
    return ModelTurn(words, calls, stop_reason)


class FakeBackend:
    """Returns scripted replies in order and records everything sent to it."""
    model = "fake-model"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.started = None
        self.sends = []

    def start(self, system_prompt, tools):
        self.started = (system_prompt, tools)

    def send(self, text=None, tool_results=None):
        self.sends.append({"text": text, "tool_results": tool_results})
        if not self.replies:
            raise AssertionError("Agent asked the model for more turns than scripted")
        return self.replies.pop(0)


def tool_results(send):
    """The tool results in one send, as simple dicts."""
    return [{"tool_use_id": r.call.id, "content": r.content, "is_error": r.is_error}
            for r in send["tool_results"]]


def make_owner(minutes=60):
    owner = Owner("Julia", available_minutes=minutes)
    zack = Pet("Zack", "dog")
    zack.add_task(Task("Feed Zack", 5, "08:00", "high"))
    owner.add_pet(zack)
    owner.add_pet(Pet("Smudge", "cat"))
    return owner


def agent_for(owner, *replies, **kwargs):
    backend = FakeBackend(*replies)
    return PlanningAgent(owner, backend, today=TODAY, **kwargs), backend


def smudge(owner):
    return owner.pets[1]


# ---- happy path -----------------------------------------------------------

def test_agent_adds_tasks_checks_plan_and_passes():
    owner = make_owner()
    agent, _ = agent_for(
        owner,
        reply(tool_call("add_task", "t1", pet_name="Smudge", description="Give Smudge meds",
                        duration_minutes=5, priority="high", time="08:30", frequency="daily")),
        reply(tool_call("build_and_check_plan", "t2")),
        reply(text("Added Smudge's meds at 08:30.")),
    )

    result = agent.run("Smudge needs kidney meds every morning")

    assert result.passed
    assert result.summary == "Added Smudge's meds at 08:30."
    assert result.model_turns == 3
    assert [t.description for t in smudge(owner).tasks] == ["Give Smudge meds"]
    assert [t.description for t in result.check.plan] == ["Feed Zack", "Give Smudge meds"]


def test_first_message_describes_pets_tasks_and_time_budget():
    owner = make_owner(minutes=45)
    agent, backend = agent_for(owner, reply(text("Nothing to change.")))

    agent.run("Anything to do?")

    assert backend.started == (SYSTEM_PROMPT, TOOLS)
    prompt = backend.sends[0]["text"]
    assert "45 minutes" in prompt
    assert "Pet: Zack (dog)" in prompt and "Feed Zack" in prompt
    assert "Pet: Smudge (cat)" in prompt
    assert "Owner's request: Anything to do?" in prompt


def test_check_tool_reports_the_real_scheduler_result():
    owner = make_owner()
    agent, backend = agent_for(
        owner,
        reply(tool_call("build_and_check_plan", "t1")),
        reply(text("Looks good.")),
    )

    agent.run("Check my plan")

    report = json.loads(tool_results(backend.sends[1])[0]["content"])
    assert report["passed"] is True
    assert report["minutes_used"] == 5
    assert report["plan"][0]["task"] == "Feed Zack"


def test_edit_and_remove_tools_change_existing_tasks():
    owner = make_owner()
    smudge(owner).add_task(Task("Brush Smudge", 15, priority="low"))
    agent, _ = agent_for(
        owner,
        reply(
            tool_call("edit_task", "t1", pet_name="zack", description="feed zack",
                      time="07:30", new_description="Breakfast for Zack"),
            tool_call("remove_task", "t2", pet_name="Smudge", description="Brush Smudge"),
        ),
        reply(text("Done.")),
    )

    result = agent.run("Feed Zack earlier and skip brushing")

    zack_task = owner.pets[0].tasks[0]
    assert (zack_task.description, zack_task.time) == ("Breakfast for Zack", "07:30")
    assert smudge(owner).tasks == []
    assert result.passed


# ---- recovering from mistakes --------------------------------------------

def test_bad_task_returns_tool_error_and_agent_corrects_it():
    owner = make_owner()
    agent, backend = agent_for(
        owner,
        reply(tool_call("add_task", "t1", pet_name="Smudge", description="Give Smudge meds",
                        duration_minutes=5, priority="high", time="8:30am", frequency="daily")),
        reply(tool_call("add_task", "t2", pet_name="Smudge", description="Give Smudge meds",
                        duration_minutes=5, priority="high", time="08:30", frequency="daily")),
        reply(text("Added meds at 08:30.")),
    )

    result = agent.run("Smudge needs meds at 8:30am")

    error = tool_results(backend.sends[1])[0]
    assert error["is_error"] is True
    assert "HH:MM" in error["content"]
    assert len(smudge(owner).tasks) == 1          # the bad call added nothing
    assert smudge(owner).tasks[0].time == "08:30"
    assert result.passed


def test_unknown_pet_and_missing_task_are_tool_errors_not_crashes():
    owner = make_owner()
    agent, backend = agent_for(
        owner,
        reply(
            tool_call("add_task", "t1", pet_name="Rex", description="Walk Rex",
                      duration_minutes=20, priority="high", time="", frequency="daily"),
            tool_call("remove_task", "t2", pet_name="Zack", description="Bath"),
            tool_call("fly_to_moon", "t3"),
        ),
        reply(text("Sorry, I couldn't find those.")),
    )

    agent.run("Walk Rex, cancel Zack's bath")

    results = tool_results(backend.sends[1])
    assert [r["tool_use_id"] for r in results] == ["t1", "t2", "t3"]  # one result per call, in one message
    assert all(r["is_error"] for r in results)
    assert "Known pets: Zack, Smudge" in results[0]["content"]
    assert "no open task named 'Bath'" in results[1]["content"]
    assert "Unknown tool" in results[2]["content"]


def test_adding_a_duplicate_task_is_rejected():
    owner = make_owner()
    agent, backend = agent_for(
        owner,
        reply(tool_call("add_task", "t1", pet_name="Zack", description="Feed Zack",
                        duration_minutes=5, priority="high", time="18:00", frequency="daily")),
        reply(text("Zack is already fed in the morning.")),
    )

    agent.run("Feed Zack")

    assert tool_results(backend.sends[1])[0]["is_error"] is True
    assert len(owner.pets[0].tasks) == 1


# ---- checking its own work -------------------------------------------------

def test_agent_is_sent_back_when_it_finishes_with_a_conflict():
    owner = make_owner()
    agent, backend = agent_for(
        owner,
        reply(tool_call("add_task", "t1", pet_name="Smudge", description="Feed Smudge",
                        duration_minutes=5, priority="high", time="08:00", frequency="daily")),
        reply(text("All set!")),                 # claims success, but 08:00 clashes
        reply(tool_call("edit_task", "t2", pet_name="Smudge", description="Feed Smudge",
                        time="08:10")),
        reply(text("Moved Smudge's breakfast to 08:10 so it doesn't clash.")),
    )

    result = agent.run("Feed Smudge at 8")

    pushback = backend.sends[2]["text"]
    assert "Conflict at 08:00" in pushback
    assert result.passed
    assert result.summary.startswith("Moved Smudge's breakfast")
    assert smudge(owner).tasks[0].time == "08:10"


def test_skipped_high_priority_task_fails_the_check():
    owner = make_owner(minutes=10)
    agent, backend = agent_for(
        owner,
        reply(tool_call("add_task", "t1", pet_name="Smudge", description="Give Smudge meds",
                        duration_minutes=10, priority="high", time="09:00", frequency="daily")),
        reply(text("Added meds.")),
        reply(tool_call("edit_task", "t2", pet_name="Smudge", description="Give Smudge meds",
                        duration_minutes=5)),
        reply(text("Shortened meds to 5 minutes so everything fits in 10.")),
    )

    result = agent.run("Add Smudge's meds")

    assert "High priority task skipped" in backend.sends[2]["text"]
    assert result.passed
    assert result.check.minutes_used == 10


def test_agent_stops_at_turn_limit_without_crashing():
    owner = make_owner()
    owner.pets[1].add_task(Task("Feed Smudge", 5, "08:00", "high"))
    never_fixes = [reply(text(f"Done ({i}).")) for i in range(3)]
    agent, backend = agent_for(owner, *never_fixes, max_model_turns=3)

    result = agent.run("Plan my day")

    assert result.status == "turn_limit"
    assert not result.passed
    assert result.model_turns == 3
    assert len(backend.sends) == 3
    assert result.check.conflicts == ["Conflict at 08:00 across pets: Feed Zack (Zack), Feed Smudge (Smudge)"]


def test_cut_off_turn_does_not_run_its_tools():
    owner = make_owner()
    agent, _ = agent_for(
        owner,
        reply(tool_call("add_task", "t1", pet_name="Smudge", description="Play",
                        duration_minutes=10, priority="low", time="", frequency="daily"),
              stop_reason="max_tokens"),
    )

    result = agent.run("Add play time")

    assert result.status == "needs_attention"
    assert "stopped before finishing" in result.summary
    assert smudge(owner).tasks == []


def test_blocked_reply_gives_a_clear_summary():
    agent, _ = agent_for(make_owner(), reply(stop_reason="refusal"))

    result = agent.run("Plan my day")

    assert result.status == "needs_attention"
    assert "safety filter" in result.summary


def test_trace_records_each_step():
    owner = make_owner()
    agent, _ = agent_for(
        owner,
        reply(tool_call("add_task", "t1", pet_name="Smudge", description="Play",
                        duration_minutes=10, priority="low", time="", frequency="daily")),
        reply(text("Added play time.")),
    )

    result = agent.run("Add play time")

    assert result.trace[0] == "Request: Add play time"
    assert any(line.startswith("Tool add_task(") and line.endswith("-> ok") for line in result.trace)
    assert "independent check passed" in result.trace[-2]
    assert result.trace[-1] == "Finished: passed after 2 model turn(s), 15/60 min planned"


# ---- guardrails -------------------------------------------------------------

@pytest.mark.parametrize("request_text", ["", "   ", "x" * (MAX_REQUEST_CHARS + 1)])
def test_empty_or_too_long_request_is_rejected_without_calling_model(request_text):
    owner = make_owner()
    agent, backend = agent_for(owner)

    result = agent.run(request_text)

    assert result.status == "rejected"
    assert backend.sends == []
    assert result.check is None


class BrokenBackend(FakeBackend):
    """A backend whose model call fails, e.g. no network or a bad API key."""

    def __init__(self, fail_on_turn=1, *replies, error=None):
        super().__init__(*replies)
        self.fail_on_turn = fail_on_turn
        self.error = error or ConnectionError("network is down")

    def send(self, text=None, tool_results=None):
        if len(self.sends) + 1 >= self.fail_on_turn:
            raise self.error
        return super().send(text, tool_results)


def test_model_failure_returns_error_result_instead_of_crashing():
    owner = make_owner()
    agent = PlanningAgent(owner, BrokenBackend(), today=TODAY)

    result = agent.run("Plan my day")

    assert result.status == "error"
    assert "No changes were made" in result.summary
    assert result.model_turns == 0
    assert result.check.passed  # the existing plan still works
    assert "Turn 1: model call failed: ConnectionError: network is down" in result.trace


def test_model_failure_mid_run_undoes_changes_from_that_run():
    owner = make_owner()
    backend = BrokenBackend(
        3,
        reply(tool_call("add_task", "t1", pet_name="Smudge", description="Play",
                        duration_minutes=10, priority="low", time="", frequency="daily"),
              tool_call("edit_task", "t2", pet_name="Zack", description="Feed Zack",
                        time="07:00", priority="low")),
        reply(tool_call("build_and_check_plan", "t3")),
    )
    agent = PlanningAgent(owner, backend, today=TODAY)

    result = agent.run("Add play time and feed Zack earlier")

    assert result.status == "error"
    assert smudge(owner).tasks == []
    zack_task = owner.pets[0].tasks[0]
    assert (zack_task.description, zack_task.time, zack_task.priority) == ("Feed Zack", "08:00", "high")


def test_new_task_limit_per_request(monkeypatch):
    monkeypatch.setattr(pawpal_agent, "MAX_NEW_TASKS_PER_RUN", 2)
    owner = make_owner()
    calls = [tool_call("add_task", f"t{i}", pet_name="Smudge", description=f"Play {i}",
                       duration_minutes=5, priority="low", time="", frequency="daily")
             for i in range(3)]
    agent, backend = agent_for(owner, reply(*calls), reply(text("Added two.")))

    agent.run("Lots of play time")

    results = tool_results(backend.sends[1])
    assert [r["is_error"] for r in results] == [False, False, True]
    assert "at most 2 new tasks" in results[2]["content"]
    assert len(smudge(owner).tasks) == 2


@pytest.mark.parametrize("tool_input, message", [
    ({"duration_minutes": MAX_TASK_MINUTES + 1}, "between 1 and"),
    ({"duration_minutes": 0}, "between 1 and"),
    ({"duration_minutes": "10"}, "whole number"),
    ({"description": "x" * (MAX_DESCRIPTION_CHARS + 1)}, "too long"),
    ({"description": "   "}, "can't be empty"),
])
def test_add_task_rejects_out_of_range_values(tool_input, message):
    owner = make_owner()
    args = dict(pet_name="Smudge", description="Play", duration_minutes=10,
                priority="low", time="", frequency="daily")
    args.update(tool_input)
    agent, backend = agent_for(owner, reply(tool_call("add_task", "t1", **args)), reply(text("ok")))

    agent.run("Add play time")

    result = tool_results(backend.sends[1])[0]
    assert result["is_error"] is True
    assert message in result["content"]
    assert smudge(owner).tasks == []


def test_edit_task_rejects_out_of_range_duration():
    owner = make_owner()
    agent, backend = agent_for(
        owner,
        reply(tool_call("edit_task", "t1", pet_name="Zack", description="Feed Zack",
                        duration_minutes=MAX_TASK_MINUTES + 1)),
        reply(text("ok")),
    )

    agent.run("Make breakfast longer")

    assert tool_results(backend.sends[1])[0]["is_error"] is True
    assert owner.pets[0].tasks[0].duration_minutes == 5


# ---- logging ----------------------------------------------------------------

def test_run_is_logged_with_run_id(caplog):
    caplog.set_level(logging.INFO, logger="pawpal.agent")
    owner = make_owner()
    agent, _ = agent_for(
        owner,
        reply(tool_call("remove_task", "t1", pet_name="Zack", description="Bath")),
        reply(text("No bath to cancel.")),
    )

    result = agent.run("Cancel Zack's bath")

    lines = [r.getMessage() for r in caplog.records if r.name == "pawpal.agent"]
    assert lines and all(line.startswith(f"[run {result.run_id}]") for line in lines)
    assert any("Model: fake-model" in line for line in lines)
    assert any("stop=tool_use, tools=remove_task" in line for line in lines)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("no open task named 'Bath'" in r.getMessage() for r in warnings)


def test_setup_logging_writes_to_file_once(tmp_path):
    log_file = tmp_path / "logs" / "agent.log"
    try:
        setup_logging(log_file)
        setup_logging(log_file)  # calling again must not add a second handler
        agent, _ = agent_for(make_owner(), reply(text("Nothing to change.")))
        result = agent.run("Check my day")
    finally:
        for handler in list(pawpal_agent.logger.handlers):
            if isinstance(handler, logging.FileHandler):
                handler.close()
                pawpal_agent.logger.removeHandler(handler)

    contents = log_file.read_text(encoding="utf-8")
    assert f"[run {result.run_id}] Request: Check my day" in contents
    assert contents.count("Request: Check my day") == 1


# ---- connecting to Gemini ----------------------------------------------------

@pytest.fixture
def no_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


def test_create_client_without_key_raises_agent_unavailable(no_api_key):
    with pytest.raises(AgentUnavailable, match="No Gemini API key"):
        create_client(env_file=None)


def test_create_client_treats_blank_key_as_missing(no_api_key, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    with pytest.raises(AgentUnavailable):
        create_client(env_file=None)


@pytest.mark.parametrize("var", ["GEMINI_API_KEY", "GOOGLE_API_KEY"])
def test_create_client_accepts_either_key_name(no_api_key, monkeypatch, var):
    monkeypatch.setenv(var, "test-key")
    assert isinstance(create_client(env_file=None), genai.Client)


def test_create_client_reads_key_from_env_file(no_api_key, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=test-key\n", encoding="utf-8")

    assert isinstance(create_client(env_file=env_file), genai.Client)


def gemini_response(*parts, finish="STOP", block_reason=None):
    """A real google-genai response object, as the SDK would return it."""
    data = {"usage_metadata": {"prompt_token_count": 900, "candidates_token_count": 40}}
    if block_reason:
        data["prompt_feedback"] = {"block_reason": block_reason}
    else:
        data["candidates"] = [{"content": {"role": "model", "parts": list(parts)},
                               "finish_reason": finish}]
    return types.GenerateContentResponse.model_validate(data)


class FakeGeminiClient:
    """Stands in for genai.Client: records generate_content calls, returns scripted responses."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.models = self

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        return self.responses.pop(0)


def test_gemini_backend_builds_tools_and_config(monkeypatch):
    monkeypatch.delenv("PAWPAL_MODEL", raising=False)
    backend = GeminiBackend(FakeGeminiClient())
    backend.start(SYSTEM_PROMPT, TOOLS)

    declarations = backend.config.tools[0].function_declarations
    assert backend.model == MODEL
    assert [d.name for d in declarations] == [t["name"] for t in TOOLS]
    assert declarations[0].parameters_json_schema["required"][0] == "pet_name"
    assert declarations[3].parameters_json_schema is None  # build_and_check_plan takes no input
    assert backend.config.system_instruction == SYSTEM_PROMPT
    assert backend.config.automatic_function_calling.disable is True


def test_pawpal_model_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("PAWPAL_MODEL", "gemini-3.6-flash")
    assert GeminiBackend(FakeGeminiClient()).model == "gemini-3.6-flash"


def test_gemini_backend_round_trip_keeps_thought_signature():
    signed_call = {
        "function_call": {"name": "add_task", "args": {
            "pet_name": "Smudge", "description": "Play", "duration_minutes": 10.0,
            "priority": "low", "time": "", "frequency": "daily"}},
        "thought_signature": "c2lnbmF0dXJl",
    }
    client = FakeGeminiClient(
        gemini_response({"text": "thinking...", "thought": True}, signed_call),
        gemini_response({"text": "Added play time."}),
    )
    backend = GeminiBackend(client, model="gemini-test")
    backend.start(SYSTEM_PROMPT, TOOLS)

    first = backend.send(text="Add play time")
    assert first.stop == "tool_use"
    assert first.text == ""                         # thought text isn't shown to the owner
    assert (first.input_tokens, first.output_tokens) == (900, 40)
    call = first.tool_calls[0]
    assert call.name == "add_task"
    assert call.args["duration_minutes"] == 10 and isinstance(call.args["duration_minutes"], int)

    second = backend.send(tool_results=[ToolResult(call, "Added 'Play' for Smudge.")])
    assert (second.stop, second.text) == ("end_turn", "Added play time.")

    history = client.calls[1]["contents"]
    assert [c.role for c in history] == ["user", "model", "user"]
    assert history[1].parts[1].thought_signature == b"signature"  # sent back unchanged
    response_part = history[2].parts[0].function_response
    assert response_part.name == "add_task"
    assert response_part.response == {"result": "Added 'Play' for Smudge."}
    assert response_part.id is None                 # Gemini gave no id, so we send none


def test_gemini_backend_sends_errors_and_echoes_call_ids():
    client = FakeGeminiClient(
        gemini_response({"function_call": {"id": "fc_1", "name": "remove_task",
                                           "args": {"pet_name": "Zack", "description": "Bath"}}}),
        gemini_response({"text": "No bath to cancel."}),
    )
    backend = GeminiBackend(client, model="gemini-test")
    backend.start(SYSTEM_PROMPT, TOOLS)

    call = backend.send(text="Cancel the bath").tool_calls[0]
    backend.send(tool_results=[ToolResult(call, "Error: no such task", is_error=True)])

    response_part = client.calls[1]["contents"][2].parts[0].function_response
    assert response_part.id == "fc_1"
    assert response_part.response == {"error": "Error: no such task"}


@pytest.mark.parametrize("response, stop", [
    (gemini_response({"text": "Too long"}, finish="MAX_TOKENS"), "max_tokens"),
    (gemini_response({"text": ""}, finish="SAFETY"), "refusal"),
    (gemini_response(block_reason="PROHIBITED_CONTENT"), "refusal"),
    (gemini_response({"text": ""}, finish="MALFORMED_FUNCTION_CALL"), "other"),
])
def test_gemini_backend_maps_finish_reasons(response, stop):
    backend = GeminiBackend(FakeGeminiClient(response), model="gemini-test")
    backend.start(SYSTEM_PROMPT, TOOLS)

    assert backend.send(text="hi").stop == stop


def test_agent_runs_end_to_end_on_gemini_backend():
    owner = make_owner()
    client = FakeGeminiClient(
        gemini_response({"function_call": {"name": "add_task", "args": {
            "pet_name": "Smudge", "description": "Give Smudge meds", "duration_minutes": 2,
            "priority": "high", "time": "08:30", "frequency": "daily"}}}),
        gemini_response({"function_call": {"name": "build_and_check_plan", "args": {}}}),
        gemini_response({"text": "Added Smudge's meds at 08:30."}),
    )
    agent = PlanningAgent(owner, GeminiBackend(client, model="gemini-test"), today=TODAY)

    result = agent.run("Smudge needs meds at 8:30")

    assert result.passed
    assert result.summary == "Added Smudge's meds at 08:30."
    assert smudge(owner).tasks[0].duration_minutes == 2
    check = json.loads(client.calls[2]["contents"][-1].parts[0].function_response.response["result"])
    assert check["passed"] is True


def client_error(code, message, status="ERROR"):
    return genai_errors.ClientError(code, {"error": {"code": code, "message": message, "status": status}})


REQUEST = httpx2.Request("POST", "https://generativelanguage.googleapis.com/")


@pytest.mark.parametrize("exc, expected", [
    (client_error(400, "API key not valid. Please pass a valid API key.", "INVALID_ARGUMENT"),
     "rejected the API key"),
    (client_error(403, "Permission denied", "PERMISSION_DENIED"), "isn't allowed"),
    (client_error(404, "models/x is not found", "NOT_FOUND"), "PAWPAL_MODEL"),
    (client_error(429, "Resource has been exhausted", "RESOURCE_EXHAUSTED"), "free-tier quota"),
    (genai_errors.ServerError(503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}}),
     "high demand"),
    (genai_errors.ServerError(500, {"error": {"code": 500, "message": "internal"}}), "having trouble"),
    (httpx2.ReadTimeout("timed out", request=REQUEST), "took too long"),
    (httpx2.ConnectError("refused", request=REQUEST), "internet connection"),
    (ValueError("No API key was provided."), "No Gemini API key"),
    (RuntimeError("something odd"), "logs/pawpal_agent.log"),
])
def test_describe_api_error(exc, expected):
    assert expected in describe_api_error(exc)


def test_quota_error_during_run_reports_friendly_message():
    backend = BrokenBackend(error=client_error(429, "Resource has been exhausted"))

    result = PlanningAgent(make_owner(), backend, today=TODAY).run("Plan my day")

    assert result.status == "error"
    assert result.summary.startswith("You've hit Gemini's rate limit")


# ---- falling back when a model is overloaded ----------------------------------

def overloaded():
    return genai_errors.ServerError(
        503, {"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}})


class OverloadedBackend(FakeBackend):
    """Like GeminiBackend: a list of models, and the first one is overloaded."""

    def __init__(self, *replies, fail_after=0, models=("model-a", "model-b")):
        super().__init__(*replies)
        self.models = list(models)
        self.model = self.models[0]
        self.fail_after = fail_after   # sends that succeed on model-a before it fails
        self.starts = []

    is_temporary_error = GeminiBackend.is_temporary_error
    fall_back = GeminiBackend.fall_back

    def start(self, system_prompt, tools):
        super().start(system_prompt, tools)
        self.starts.append(self.model)

    def send(self, text=None, tool_results=None):
        if self.model == "model-a" and len(self.sends) >= self.fail_after:
            raise overloaded()
        return super().send(text, tool_results)


def test_overloaded_model_falls_back_and_starts_over():
    owner = make_owner()
    backend = OverloadedBackend(
        # model-a adds a task, then becomes overloaded on its next turn
        reply(tool_call("add_task", "t1", pet_name="Smudge", description="Play",
                        duration_minutes=10, priority="low", time="", frequency="daily")),
        # model-b starts the request over from scratch
        reply(tool_call("add_task", "t2", pet_name="Smudge", description="Play",
                        duration_minutes=10, priority="low", time="", frequency="daily")),
        reply(text("Added play time.")),
        fail_after=1,
    )
    agent = PlanningAgent(owner, backend, today=TODAY)

    result = agent.run("Add play time")

    assert result.passed
    assert result.model == "model-b"
    assert backend.starts == ["model-a", "model-b"]
    assert [t.description for t in smudge(owner).tasks] == ["Play"]  # model-a's add was undone
    assert backend.sends[1]["text"].endswith("Owner's request: Add play time")  # fresh start
    assert any("model-a is unavailable (Gemini is in high demand" in line for line in result.trace)


def test_error_when_every_model_is_overloaded():
    class AlwaysOverloaded(OverloadedBackend):
        def send(self, text=None, tool_results=None):
            raise overloaded()

    owner = make_owner()
    backend = AlwaysOverloaded()
    result = PlanningAgent(owner, backend, today=TODAY).run("Plan my day")

    assert result.status == "error"
    assert backend.starts == ["model-a", "model-b"]
    assert result.summary.startswith("Gemini is in high demand right now")
    assert [t.description for t in owner.get_all_tasks()] == ["Feed Zack"]


def test_non_temporary_error_does_not_fall_back():
    class BadKey(OverloadedBackend):
        def send(self, text=None, tool_results=None):
            raise client_error(400, "API key not valid.", "INVALID_ARGUMENT")

    backend = BadKey()
    result = PlanningAgent(make_owner(), backend, today=TODAY).run("Plan my day")

    assert result.status == "error"
    assert backend.starts == ["model-a"]
    assert "rejected the API key" in result.summary


def test_gemini_backend_model_list_and_fallback(monkeypatch):
    monkeypatch.delenv("PAWPAL_MODEL", raising=False)
    monkeypatch.delenv("PAWPAL_FALLBACK_MODELS", raising=False)
    backend = GeminiBackend(FakeGeminiClient())

    assert backend.models == ["gemini-3.8-flash", "gemini-3.6-flash"]  # primary not repeated
    assert backend.fall_back() is True and backend.model == "gemini-3.6-flash"
    assert backend.fall_back() is False and backend.model == "gemini-3.6-flash"


def test_fallback_models_come_from_env(monkeypatch):
    monkeypatch.setenv("PAWPAL_MODEL", "gemini-3.6-flash")
    monkeypatch.setenv("PAWPAL_FALLBACK_MODELS", " gemini-x , gemini-3.6-flash,gemini-y ")
    assert GeminiBackend(FakeGeminiClient()).models == ["gemini-3.6-flash", "gemini-x", "gemini-y"]


@pytest.mark.parametrize("exc, temporary", [
    (overloaded(), True),
    (client_error(429, "Resource has been exhausted", "RESOURCE_EXHAUSTED"), True),
    (genai_errors.ServerError(500, {"error": {"code": 500, "message": "internal"}}), True),
    (client_error(400, "API key not valid.", "INVALID_ARGUMENT"), False),
    (client_error(404, "not found", "NOT_FOUND"), False),
    (ConnectionError("down"), False),
])
def test_which_errors_are_temporary(exc, temporary):
    assert GeminiBackend(FakeGeminiClient(), model="m").is_temporary_error(exc) is temporary


def test_client_waits_longer_between_retries(no_api_key, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = create_client(env_file=None)
    retry = client._api_client._http_options.retry_options
    assert (retry.attempts, retry.initial_delay, retry.max_delay) == (3, 2.0, 10.0)


# ---- due dates in what the model sees ------------------------------------------

def test_prompt_says_when_each_task_is_due():
    from datetime import timedelta
    owner = make_owner()
    zack = owner.pets[0]
    zack.add_task(Task("Bath Zack", 20, frequency="weekly", due_date=TODAY + timedelta(days=6)))
    zack.add_task(Task("Zack's flea meds", 2, priority="high", due_date=TODAY - timedelta(days=2)))
    done = Task("Brush Zack", 10)
    zack.add_task(done)
    done.mark_complete(on=TODAY)
    agent, backend = agent_for(owner, reply(text("Nothing to change.")))

    agent.run("Anything to do?")

    prompt = backend.sends[0]["text"]
    assert f"Today: {TODAY:%A %B %d, %Y}" in prompt
    assert "Feed Zack: 5 min, high priority, 08:00, daily, due today" in prompt
    later = TODAY + timedelta(days=6)
    assert f"Bath Zack: 20 min, medium priority, anytime, weekly, next due {later:%A %B %d, %Y} (not in today's plan)" in prompt
    earlier = TODAY - timedelta(days=2)
    assert f"overdue since {earlier:%A %B %d, %Y} (due today)" in prompt
    assert "Brush Zack" not in prompt          # completed tasks aren't listed
    assert "left out of the plan is expected" in backend.started[0]

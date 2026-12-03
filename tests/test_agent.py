"""Offline tests for the PawPal+ planning agent.

FakeClient stands in for the Claude API: it plays back a script of responses
and records every request, so these tests are free, fast, and give the same
result every time.
"""
import json
from datetime import date
from types import SimpleNamespace

from pawpal_agent import TOOLS, PlanningAgent
from pawpal_system import Owner, Pet, Task

TODAY = date(2026, 11, 5)


# ---- fake model ---------------------------------------------------------

def text(message):
    return SimpleNamespace(type="text", text=message)


def tool_call(name, call_id, **tool_input):
    return SimpleNamespace(type="tool_use", name=name, id=call_id, input=tool_input)


def reply(*blocks, stop_reason=None):
    if stop_reason is None:
        stop_reason = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


class FakeClient:
    """Returns scripted responses in order and records each request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self  # so the agent can call client.messages.create(...)

    def create(self, **request):
        # Copy the message list: the agent keeps appending to the same list.
        self.requests.append({**request, "messages": list(request["messages"])})
        if not self.responses:
            raise AssertionError("Agent asked the model for more turns than scripted")
        return self.responses.pop(0)


def tool_results(request):
    """The tool_result blocks in the last user message of a request."""
    return request["messages"][-1]["content"]


def make_owner(minutes=60):
    owner = Owner("Julia", available_minutes=minutes)
    zack = Pet("Zack", "dog")
    zack.add_task(Task("Feed Zack", 5, "08:00", "high"))
    owner.add_pet(zack)
    owner.add_pet(Pet("Smudge", "cat"))
    return owner


def agent_for(owner, *responses, **kwargs):
    client = FakeClient(*responses)
    return PlanningAgent(owner, client, today=TODAY, **kwargs), client


def smudge(owner):
    return owner.pets[1]


# ---- happy path -----------------------------------------------------------

def test_agent_adds_tasks_checks_plan_and_passes():
    owner = make_owner()
    agent, client = agent_for(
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


def test_first_request_describes_pets_tasks_and_time_budget():
    owner = make_owner(minutes=45)
    agent, client = agent_for(owner, reply(text("Nothing to change.")))

    agent.run("Anything to do?")

    first = client.requests[0]
    prompt = first["messages"][0]["content"]
    assert "45 minutes" in prompt
    assert "Pet: Zack (dog)" in prompt and "Feed Zack" in prompt
    assert "Pet: Smudge (cat)" in prompt
    assert "Owner's request: Anything to do?" in prompt
    assert first["tools"] is TOOLS


def test_check_tool_reports_the_real_scheduler_result():
    owner = make_owner()
    agent, client = agent_for(
        owner,
        reply(tool_call("build_and_check_plan", "t1")),
        reply(text("Looks good.")),
    )

    agent.run("Check my plan")

    report = json.loads(tool_results(client.requests[1])[0]["content"])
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
    agent, client = agent_for(
        owner,
        reply(tool_call("add_task", "t1", pet_name="Smudge", description="Give Smudge meds",
                        duration_minutes=5, priority="high", time="8:30am", frequency="daily")),
        reply(tool_call("add_task", "t2", pet_name="Smudge", description="Give Smudge meds",
                        duration_minutes=5, priority="high", time="08:30", frequency="daily")),
        reply(text("Added meds at 08:30.")),
    )

    result = agent.run("Smudge needs meds at 8:30am")

    error = tool_results(client.requests[1])[0]
    assert error["is_error"] is True
    assert "HH:MM" in error["content"]
    assert len(smudge(owner).tasks) == 1          # the bad call added nothing
    assert smudge(owner).tasks[0].time == "08:30"
    assert result.passed


def test_unknown_pet_and_missing_task_are_tool_errors_not_crashes():
    owner = make_owner()
    agent, client = agent_for(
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

    results = tool_results(client.requests[1])
    assert [r["tool_use_id"] for r in results] == ["t1", "t2", "t3"]  # one result per call, in one message
    assert all(r["is_error"] for r in results)
    assert "Known pets: Zack, Smudge" in results[0]["content"]
    assert "no open task named 'Bath'" in results[1]["content"]
    assert "Unknown tool" in results[2]["content"]


def test_adding_a_duplicate_task_is_rejected():
    owner = make_owner()
    agent, client = agent_for(
        owner,
        reply(tool_call("add_task", "t1", pet_name="Zack", description="Feed Zack",
                        duration_minutes=5, priority="high", time="18:00", frequency="daily")),
        reply(text("Zack is already fed in the morning.")),
    )

    agent.run("Feed Zack")

    assert tool_results(client.requests[1])[0]["is_error"] is True
    assert len(owner.pets[0].tasks) == 1


# ---- checking its own work -------------------------------------------------

def test_agent_is_sent_back_when_it_finishes_with_a_conflict():
    owner = make_owner()
    agent, client = agent_for(
        owner,
        reply(tool_call("add_task", "t1", pet_name="Smudge", description="Feed Smudge",
                        duration_minutes=5, priority="high", time="08:00", frequency="daily")),
        reply(text("All set!")),                 # claims success, but 08:00 clashes
        reply(tool_call("edit_task", "t2", pet_name="Smudge", description="Feed Smudge",
                        time="08:10")),
        reply(text("Moved Smudge's breakfast to 08:10 so it doesn't clash.")),
    )

    result = agent.run("Feed Smudge at 8")

    pushback = client.requests[2]["messages"][-1]["content"]
    assert "Conflict at 08:00" in pushback
    assert result.passed
    assert result.summary.startswith("Moved Smudge's breakfast")
    assert smudge(owner).tasks[0].time == "08:10"


def test_skipped_high_priority_task_fails_the_check():
    owner = make_owner(minutes=10)
    agent, client = agent_for(
        owner,
        reply(tool_call("add_task", "t1", pet_name="Smudge", description="Give Smudge meds",
                        duration_minutes=10, priority="high", time="09:00", frequency="daily")),
        reply(text("Added meds.")),
        reply(tool_call("edit_task", "t2", pet_name="Smudge", description="Give Smudge meds",
                        duration_minutes=5)),
        reply(text("Shortened meds to 5 minutes so everything fits in 10.")),
    )

    result = agent.run("Add Smudge's meds")

    assert "High priority task skipped" in client.requests[2]["messages"][-1]["content"]
    assert result.passed
    assert result.check.minutes_used == 10


def test_agent_stops_at_turn_limit_without_crashing():
    owner = make_owner()
    clash = lambda i: reply(text(f"Done ({i})."))  # never fixes the conflict
    owner.pets[1].add_task(Task("Feed Smudge", 5, "08:00", "high"))
    agent, client = agent_for(owner, *[clash(i) for i in range(3)], max_model_turns=3)

    result = agent.run("Plan my day")

    assert result.status == "turn_limit"
    assert not result.passed
    assert result.model_turns == 3
    assert len(client.requests) == 3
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
    assert smudge(owner).tasks == []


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
    assert result.trace[-1] == "Finished: passed"

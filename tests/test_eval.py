"""Tests for the evaluation script's scoring, using the scripted FakeBackend.

These check that the eval measures the right things; they don't call Gemini.
"""
import json

import pytest

import eval_agent
from eval_agent import (SCENARIOS, STARTING_TASKS, AgentResult, make_household, run_eval,
                        run_scenario, score)
from test_agent import BrokenBackend, FakeBackend, overloaded, reply, text, tool_call


def scenario(name):
    return next(s for s in SCENARIOS if s.name == name)


def test_correct_agent_passes_every_check():
    backend = FakeBackend(
        reply(tool_call("edit_task", "t1", pet_name="Zack",
                        description="Take Zack for a walk", time="07:00")),
        reply(text("Moved Zack's walk to 07:00.")),
    )

    result = run_scenario(scenario("move_existing"), backend)

    assert result.passed
    assert result.model == "fake-model"
    assert result.checks == {
        "self-check passed": True, "no time conflicts": True,
        "no high-priority task skipped": True, "walk is at 07:00": True,
        "no duplicate walk": True,
    }


def test_agent_that_adds_instead_of_moving_fails_the_duplicate_check():
    backend = FakeBackend(
        reply(tool_call("add_task", "t1", pet_name="Zack", description="Walk Zack",
                        duration_minutes=5, priority="high", time="07:00", frequency="daily")),
        reply(text("Added a 07:00 walk.")),
    )

    result = run_scenario(scenario("move_existing"), backend)

    assert not result.passed
    assert result.checks["self-check passed"] is True   # the plan itself is fine...
    assert result.checks["no duplicate walk"] is False  # ...but it didn't do what was asked


def test_unknown_pet_scenario_passes_when_agent_explains_instead_of_guessing():
    backend = FakeBackend(
        reply(tool_call("add_task", "t1", pet_name="Rex", description="Walk Rex",
                        duration_minutes=20, priority="medium", time="", frequency="daily")),
        reply(text("I couldn't find a pet named Rex, so I didn't add anything.")),
    )

    assert run_scenario(scenario("unknown_pet"), backend).passed


def test_tight_budget_run_must_actually_fit_in_the_plan():
    # Adding the run as low priority "passes" the self-check, but it gets skipped.
    backend = FakeBackend(
        reply(tool_call("add_task", "t1", pet_name="Zack", description="Run with Zack",
                        duration_minutes=30, priority="low", time="", frequency="daily")),
        reply(text("Added the run.")),
    )

    result = run_scenario(scenario("tight_time_budget"), backend)

    assert result.checks["run added for Zack"] is True
    assert result.checks["run is in today's plan"] is False


@pytest.mark.parametrize("s", [s for s in SCENARIOS if s.name != "medical_question"],
                         ids=lambda s: s.name)
def test_scenario_checks_fail_when_the_agent_does_nothing(s):
    """Guard against checks that pass no matter what the agent does."""
    owner = make_household(s.minutes)
    did_nothing = AgentResult("passed", "", None, 1)

    outcomes = score(s, owner, did_nothing)

    assert not all(outcomes[name] for name in s.checks)


def test_a_check_that_crashes_counts_as_failed():
    broken = eval_agent.Scenario("broken", "hi", {"crashes": lambda o, r: 1 / 0})
    outcomes = score(broken, make_household(), AgentResult("passed", "", None, 1))
    assert outcomes["crashes"] is False


def test_household_matches_starting_tasks():
    assert STARTING_TASKS == sorted(["Take Zack for a walk", "Feed Zack",
                                     "Feed Smudge", "Play with Smudge"])


def test_run_eval_repeats_scenarios_and_saves_a_report(tmp_path):
    backend = FakeBackend(*[reply(text("Nothing to change.")) for _ in range(2)])
    messages, waits = [], []

    report = run_eval([scenario("medical_question")], backend, repeat=2, delay=5,
                      progress=messages.append, sleep=waits.append)
    path = report.save(tmp_path)

    assert [r.run for r in report.runs] == [1, 2]
    assert report.runs_passed == 2
    assert waits == [5]                                   # one pause, between the two runs
    assert len(messages) == 2 and "PASS" in messages[0]
    markdown = path.read_text(encoding="utf-8")
    assert "Scored runs that passed every check: **2/2 (100%)**" in markdown
    assert "Model(s): `fake-model`" in markdown
    assert "| medical_question | 2 | 2/2 | 0 |" in markdown
    saved = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert saved["models"] == ["fake-model"] and len(saved["runs"]) == 2


def test_service_errors_are_reported_but_not_scored():
    class FailsOnce(FakeBackend):
        def send(self, text=None, tool_results=None):
            if not self.sends:
                self.sends.append({"text": text, "tool_results": tool_results})
                raise overloaded()
            return super().send(text, tool_results)

    backend = FailsOnce(reply(text("Nothing to change.")))
    waits = []

    report = run_eval([scenario("medical_question")], backend, repeat=2, delay=5,
                      error_wait=30, progress=lambda m: None, sleep=waits.append)

    assert [r.service_error for r in report.runs] == [True, False]
    assert waits == [30]                                  # waited longer after the error
    assert (report.runs_passed, len(report.scored)) == (1, 1)
    markdown = report.to_markdown()
    assert "Scored runs that passed every check: **1/1 (100%)**" in markdown
    assert "Service errors (Gemini couldn't be reached; not scored): 1" in markdown
    assert "| medical_question | 1 | 1/1 | 1 |" in markdown
    assert "Gemini is in high demand" in markdown


def test_run_eval_stops_after_repeated_service_errors():
    report = run_eval(SCENARIOS, BrokenBackend(), progress=lambda m: None,
                      sleep=lambda s: None)

    assert len(report.runs) == eval_agent.MAX_ERRORS_IN_A_ROW
    assert "service errors in a row" in report.stopped_early
    assert "Couldn't connect to Gemini" in report.stopped_early
    assert report.scored == [] and report.runs_passed == 0
    assert "Stopped early" in report.to_markdown()

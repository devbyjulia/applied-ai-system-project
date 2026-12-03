"""AI planning agent for PawPal+.

The agent turns a plain-English request ("my senior cat needs meds twice a day
and I only have 45 minutes") into care tasks, then runs the real Scheduler to
check its work and revises until the plan passes:

    plan  -> the model reads the owner's pets, tasks, and time budget
    act   -> it calls tools that add, edit, or remove tasks
    check -> build_and_check_plan runs Scheduler.generate_plan + detect_conflicts
    fix   -> if the check fails, the agent is told why and gets another turn

The loop is written by hand (not the SDK tool runner) so the code, not the
model, decides when the work is done: when the model says it's finished, the
agent re-runs the check itself and sends it back to work if the plan still
fails. A hard limit on model turns keeps a run from going on forever.

Guardrails:
    - requests that are empty or too long are rejected before any model call
    - tools only touch existing pets and cap new tasks, task length, and names
    - a tool that fails returns an error the model can fix; nothing crashes
    - if the model can't be reached, every change from the run is undone

Every step is logged to the "pawpal.agent" logger; call setup_logging() to
also write it to logs/pawpal_agent.log.

The model client is passed in, so tests can use a scripted fake client and
run offline.
"""
import copy
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from pawpal_system import PRIORITY_RANK, RECURRENCE_DAYS, Owner, Pet, Scheduler, Task

MODEL = "claude-opus-5-5"
MAX_MODEL_TURNS = 6
MAX_TOKENS = 16000

# Guardrail limits
MAX_REQUEST_CHARS = 2000
MAX_NEW_TASKS_PER_RUN = 10
MAX_TASK_MINUTES = 240
MAX_DESCRIPTION_CHARS = 80

LOG_FILE = Path(__file__).resolve().parent / "logs" / "pawpal_agent.log"
logger = logging.getLogger("pawpal.agent")

SYSTEM_PROMPT = f"""\
You are PawPal+, a pet care planning assistant. You turn the owner's request \
into care tasks for their existing pets and make sure the resulting daily plan works.

How to work:
1. Read the current pets, tasks, and time budget in the request.
2. Use add_task, edit_task, and remove_task to make the changes the request needs. \
Only use the pet names listed. Don't duplicate a task that already exists; edit it instead.
3. Call build_and_check_plan to see the schedule the PawPal+ scheduler produces.
4. If the check reports problems (two tasks at the same start time, or a high \
priority task skipped for lack of time), fix them: move a start time, shorten a \
task, lower the priority of something less important, or remove it. Then check again.
5. When the check passes, reply with a short summary for the owner: what you \
changed and why. Mention any trade-offs (for example, a low priority task that \
didn't fit today).

Times are 24-hour "HH:MM" strings. Leave time empty for tasks that can happen \
whenever the owner is free. Priorities are "high" (health and safety: meds, \
feeding), "medium", or "low" (nice to have).

Limits: at most {MAX_NEW_TASKS_PER_RUN} new tasks per request, each at most \
{MAX_TASK_MINUTES} minutes, with a description of at most {MAX_DESCRIPTION_CHARS} \
characters. If the request asks for something PawPal+ can't do (a pet that isn't \
listed, medical advice), say so in your summary instead of guessing."""

TOOLS: list[dict[str, Any]] = [
    {
        "name": "add_task",
        "description": "Add a new care task to one of the owner's existing pets.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pet_name": {"type": "string", "description": "Name of an existing pet."},
                "description": {"type": "string", "description": "Short task name, e.g. 'Give Smudge kidney meds'."},
                "duration_minutes": {"type": "integer", "description": "How long the task takes, in minutes."},
                "priority": {"type": "string", "enum": list(PRIORITY_RANK)},
                "time": {"type": "string", "description": "Preferred start time as 24-hour 'HH:MM', or '' for any time."},
                "frequency": {"type": "string", "enum": list(RECURRENCE_DAYS)},
            },
            "required": ["pet_name", "description", "duration_minutes", "priority", "time", "frequency"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "edit_task",
        "description": (
            "Change fields on an existing, not-yet-completed task, found by pet name "
            "and current description. Only include the fields you want to change."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pet_name": {"type": "string"},
                "description": {"type": "string", "description": "The task's current description."},
                "new_description": {"type": "string"},
                "duration_minutes": {"type": "integer"},
                "priority": {"type": "string", "enum": list(PRIORITY_RANK)},
                "time": {"type": "string", "description": "24-hour 'HH:MM', or '' for any time."},
                "frequency": {"type": "string", "enum": list(RECURRENCE_DAYS)},
            },
            "required": ["pet_name", "description"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "remove_task",
        "description": "Remove an existing, not-yet-completed task, found by pet name and description.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pet_name": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["pet_name", "description"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "build_and_check_plan",
        "description": (
            "Run the PawPal+ scheduler on today's due tasks and report the plan, "
            "skipped tasks, time conflicts, minutes used, and whether the plan passes."
        ),
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        "strict": True,
    },
]


def setup_logging(log_file: str | Path = LOG_FILE, level: int = logging.INFO) -> Path:
    """Also write agent logs to a file. Safe to call more than once."""
    log_file = Path(log_file).resolve()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(level)
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler) and Path(handler.baseFilename) == log_file:
            return log_file
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    logger.addHandler(handler)
    return log_file


class ToolError(Exception):
    """A tool call the agent made could not be carried out; sent back to the model."""


@dataclass
class PlanCheck:
    """The result of running the real scheduler on the owner's current tasks."""
    plan: list[Task]
    skipped: list[Task]
    conflicts: list[str]
    minutes_used: int
    available_minutes: int

    @property
    def skipped_high_priority(self) -> list[Task]:
        return [t for t in self.skipped if t.priority == "high"]

    @property
    def problems(self) -> list[str]:
        """Everything that keeps the plan from passing; empty means it passes."""
        issues = list(self.conflicts)
        for task in self.skipped_high_priority:
            issues.append(
                f"High priority task skipped for lack of time: {task.description} "
                f"({task.pet_name}, {task.duration_minutes} min)"
            )
        return issues

    @property
    def passed(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, Any]:
        def row(t: Task) -> dict[str, Any]:
            return {
                "pet": t.pet_name, "task": t.description, "time": t.time or "anytime",
                "minutes": t.duration_minutes, "priority": t.priority,
            }
        return {
            "passed": self.passed,
            "problems": self.problems,
            "minutes_used": self.minutes_used,
            "available_minutes": self.available_minutes,
            "plan": [row(t) for t in self.plan],
            "skipped": [row(t) for t in self.skipped],
        }


@dataclass
class AgentResult:
    """What happened during one agent run.

    status is one of:
        passed           the scheduler check passes
        needs_attention  the model stopped early (cut off or refused); changes kept
        turn_limit       ran out of model turns with the check still failing; changes kept
        error            the model couldn't be reached; all changes undone
        rejected         the request was empty or too long; the model wasn't called
    """
    status: str
    summary: str                     # the model's final message to the owner
    check: PlanCheck | None          # the last scheduler check
    model_turns: int
    trace: list[str] = field(default_factory=list)  # step-by-step log of the run
    run_id: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "passed"


class PlanningAgent:
    """Plans, acts, and checks its own work against the PawPal+ scheduler."""

    def __init__(self, owner: Owner, client: Any, model: str = MODEL,
                 max_model_turns: int = MAX_MODEL_TURNS, today: date | None = None):
        self.owner = owner
        self.client = client
        self.model = model
        self.max_model_turns = max_model_turns
        self.today = today
        self.trace: list[str] = []
        self.run_id = ""
        self.tasks_added = 0

    # ---- the agent loop -------------------------------------------------

    def run(self, request: str) -> AgentResult:
        """Carry out the owner's request and return the checked result."""
        self.trace = []
        self.run_id = uuid.uuid4().hex[:8]
        self.tasks_added = 0
        request = request.strip()
        self._log(f"Request: {request[:MAX_REQUEST_CHARS]}")

        if not request:
            return self._reject("Please describe what you'd like PawPal+ to plan.")
        if len(request) > MAX_REQUEST_CHARS:
            return self._reject(f"That request is too long ({len(request)} characters). "
                                f"Please keep it under {MAX_REQUEST_CHARS}.")

        snapshot = self._snapshot()
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": f"{self.describe_owner()}\n\nOwner's request: {request}"}
        ]
        summary = ""

        for turn in range(1, self.max_model_turns + 1):
            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=MAX_TOKENS,
                    system=SYSTEM_PROMPT,
                    tools=TOOLS,
                    messages=messages,
                )
            except Exception as exc:  # any failure reaching the model ends the run safely
                self._log(f"Turn {turn}: model call failed: {type(exc).__name__}: {exc}",
                          logging.ERROR, exc_info=True)
                self._restore(snapshot)
                self._log("Undid all changes from this run")
                return self._finish(
                    "error",
                    "The AI planner couldn't be reached, so no changes were made. "
                    "You can still add tasks by hand.",
                    turn - 1,
                )
            self._log_usage(turn, response)

            # Keep every block (including thinking) so the next turn has full context.
            messages.append({"role": "assistant", "content": response.content})
            text = " ".join(b.text for b in response.content if b.type == "text").strip()
            if text:
                summary = text

            if response.stop_reason == "tool_use":
                results = [self._run_tool(b) for b in response.content if b.type == "tool_use"]
                messages.append({"role": "user", "content": results})
                continue

            if response.stop_reason != "end_turn":
                # e.g. "max_tokens" or "refusal": don't run anything from a cut-off turn.
                self._log(f"Turn {turn}: model stopped early ({response.stop_reason})",
                          logging.WARNING)
                return self._finish("needs_attention", summary, turn)

            # The model says it's done. Verify that ourselves rather than trusting it.
            check = self.check_plan()
            self._log(f"Turn {turn}: model finished; independent check "
                      f"{'passed' if check.passed else 'failed'}")
            if check.passed:
                return self._finish("passed", summary, turn, check)
            for problem in check.problems:
                self._log(f"  problem: {problem}", logging.WARNING)
            messages.append({
                "role": "user",
                "content": "The PawPal+ scheduler check still fails:\n- "
                           + "\n- ".join(check.problems)
                           + "\nPlease fix these, run build_and_check_plan, then summarize again.",
            })

        self._log(f"Stopped after {self.max_model_turns} model turns", logging.WARNING)
        check = self.check_plan()
        return self._finish("passed" if check.passed else "turn_limit",
                            summary, self.max_model_turns, check)

    def _finish(self, status: str, summary: str, turns: int,
                check: PlanCheck | None = None) -> AgentResult:
        check = check or self.check_plan()
        level = logging.INFO if status == "passed" else logging.WARNING
        self._log(f"Finished: {status} after {turns} model turn(s), "
                  f"{check.minutes_used}/{check.available_minutes} min planned", level)
        return AgentResult(status, summary, check, turns, list(self.trace), self.run_id)

    def _reject(self, reason: str) -> AgentResult:
        self._log(f"Rejected request: {reason}", logging.WARNING)
        return AgentResult("rejected", reason, None, 0, list(self.trace), self.run_id)

    # ---- tools ------------------------------------------------------------

    def _run_tool(self, block: Any) -> dict[str, Any]:
        """Run one tool call; any failure becomes an error result the model can fix."""
        handlers = {
            "add_task": self.tool_add_task,
            "edit_task": self.tool_edit_task,
            "remove_task": self.tool_remove_task,
            "build_and_check_plan": self.tool_build_and_check_plan,
        }
        handler = handlers.get(block.name)
        args = block.input if isinstance(block.input, dict) else {}
        try:
            if handler is None:
                raise ToolError(f"Unknown tool {block.name!r}")
            if not isinstance(block.input, dict):
                raise ToolError("Tool input must be a JSON object")
            content = handler(**args)
            self._log(f"Tool {block.name}({_short(args)}) -> ok")
            return {"type": "tool_result", "tool_use_id": block.id, "content": content}
        except (ToolError, ValueError, TypeError) as exc:
            # ValueError comes from Task's own validation (bad time, priority, ...).
            self._log(f"Tool {block.name}({_short(args)}) -> error: {exc}", logging.WARNING)
            return {"type": "tool_result", "tool_use_id": block.id,
                    "content": f"Error: {exc}", "is_error": True}

    def tool_add_task(self, pet_name: str, description: str, duration_minutes: int,
                      priority: str = "medium", time: str = "",
                      frequency: str = "daily") -> str:
        if self.tasks_added >= MAX_NEW_TASKS_PER_RUN:
            raise ToolError(f"Limit reached: at most {MAX_NEW_TASKS_PER_RUN} new tasks per request")
        pet = self._find_pet(pet_name)
        description = _check_description(description)
        _check_minutes(duration_minutes)
        if self._find_open_task(pet, description, required=False):
            raise ToolError(f"{pet.name} already has a task named {description!r}; edit it instead")
        pet.add_task(Task(description, duration_minutes, time, priority, frequency))
        self.tasks_added += 1
        return f"Added {description!r} for {pet.name}."

    def tool_edit_task(self, pet_name: str, description: str, **changes: Any) -> str:
        pet = self._find_pet(pet_name)
        task = self._find_open_task(pet, description)
        if "new_description" in changes:
            changes["description"] = _check_description(changes.pop("new_description"))
        if "duration_minutes" in changes:
            _check_minutes(changes["duration_minutes"])
        if not changes:
            raise ToolError("No changes given")
        pet.edit_task(task, **changes)
        return f"Updated {description!r} for {pet.name}: {_short(changes)}."

    def tool_remove_task(self, pet_name: str, description: str) -> str:
        pet = self._find_pet(pet_name)
        pet.remove_task(self._find_open_task(pet, description))
        return f"Removed {description!r} from {pet.name}."

    def tool_build_and_check_plan(self) -> str:
        check = self.check_plan()
        return json.dumps(check.to_dict())

    # ---- helpers ----------------------------------------------------------

    def check_plan(self) -> PlanCheck:
        """Run the real scheduler and collect everything the agent is judged on."""
        scheduler = Scheduler(self.owner)
        plan = scheduler.generate_plan(self.today)
        return PlanCheck(
            plan=plan,
            skipped=list(scheduler.skipped),
            conflicts=scheduler.detect_conflicts(),
            minutes_used=sum(t.duration_minutes for t in plan),
            available_minutes=self.owner.available_minutes,
        )

    def describe_owner(self) -> str:
        """The owner's current state, given to the model at the start of a run."""
        lines = [f"Owner: {self.owner.name}",
                 f"Time available today: {self.owner.available_minutes} minutes"]
        if self.owner.preferences:
            lines.append(f"Preferences: {', '.join(self.owner.preferences)}")
        if not self.owner.pets:
            lines.append("Pets: none")
        for pet in self.owner.pets:
            lines.append(f"Pet: {pet.name} ({pet.species})")
            open_tasks = [t for t in pet.tasks if not t.completed]
            if not open_tasks:
                lines.append("  (no tasks yet)")
            for t in open_tasks:
                lines.append(f"  - {t.description}: {t.duration_minutes} min, "
                             f"{t.priority} priority, {t.time or 'anytime'}, {t.frequency}")
        return "\n".join(lines)

    def _find_pet(self, name: str) -> Pet:
        for pet in self.owner.pets:
            if pet.name.lower() == name.strip().lower():
                return pet
        known = ", ".join(p.name for p in self.owner.pets) or "none"
        raise ToolError(f"No pet named {name!r}. Known pets: {known}")

    def _find_open_task(self, pet: Pet, description: str,
                        required: bool = True) -> Task | None:
        wanted = description.strip().lower()
        for task in pet.tasks:
            if not task.completed and task.description.lower() == wanted:
                return task
        if required:
            names = ", ".join(repr(t.description) for t in pet.tasks if not t.completed) or "none"
            raise ToolError(f"{pet.name} has no open task named {description!r}. Open tasks: {names}")
        return None

    def _snapshot(self) -> list[tuple[Pet, list[Task]]]:
        """Copy every pet's tasks so a failed run can be undone."""
        return [(pet, copy.deepcopy(pet.tasks)) for pet in self.owner.pets]

    def _restore(self, snapshot: list[tuple[Pet, list[Task]]]) -> None:
        for pet, tasks in snapshot:
            pet.tasks = tasks

    def _log_usage(self, turn: int, response: Any) -> None:
        """Log what the model asked for and, for real API responses, the tokens used."""
        tools = [b.name for b in response.content if b.type == "tool_use"]
        message = f"Turn {turn}: stop_reason={response.stop_reason}"
        if tools:
            message += f", tools={', '.join(tools)}"
        usage = getattr(response, "usage", None)
        if usage is not None:
            message += f", tokens in={usage.input_tokens} out={usage.output_tokens}"
        logger.info("[run %s] %s", self.run_id, message)

    def _log(self, message: str, level: int = logging.INFO, exc_info: bool = False) -> None:
        """Record a step in the run's trace and in the log."""
        self.trace.append(message)
        logger.log(level, "[run %s] %s", self.run_id, message, exc_info=exc_info)


def _check_description(description: str) -> str:
    description = description.strip()
    if not description:
        raise ToolError("description can't be empty")
    if len(description) > MAX_DESCRIPTION_CHARS:
        raise ToolError(f"description is too long (max {MAX_DESCRIPTION_CHARS} characters)")
    return description


def _check_minutes(minutes: Any) -> None:
    if isinstance(minutes, bool) or not isinstance(minutes, int):
        raise ToolError("duration_minutes must be a whole number")
    if not 0 < minutes <= MAX_TASK_MINUTES:
        raise ToolError(f"duration_minutes must be between 1 and {MAX_TASK_MINUTES}")


def _short(data: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in data.items())

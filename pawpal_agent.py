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

The model client is passed in, so tests can use a scripted fake client and
run offline.
"""
import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from pawpal_system import PRIORITY_RANK, RECURRENCE_DAYS, Owner, Pet, Scheduler, Task

MODEL = "claude-opus-5-5"
MAX_MODEL_TURNS = 6
MAX_TOKENS = 16000

SYSTEM_PROMPT = """\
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
feeding), "medium", or "low" (nice to have)."""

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
    """What happened during one agent run."""
    status: str                      # "passed", "needs_attention", or "turn_limit"
    summary: str                     # the model's final message to the owner
    check: PlanCheck | None          # the last scheduler check
    model_turns: int
    trace: list[str] = field(default_factory=list)  # step-by-step log of the run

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

    # ---- the agent loop -------------------------------------------------

    def run(self, request: str) -> AgentResult:
        """Carry out the owner's request and return the checked result."""
        self.trace = []
        self._log(f"Request: {request}")
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": f"{self.describe_owner()}\n\nOwner's request: {request}"}
        ]
        summary = ""
        check: PlanCheck | None = None

        for turn in range(1, self.max_model_turns + 1):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=messages,
            )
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
                self._log(f"Turn {turn}: model stopped early ({response.stop_reason})")
                check = self.check_plan()
                return self._finish("needs_attention", summary, check, turn)

            # The model says it's done. Verify that ourselves rather than trusting it.
            check = self.check_plan()
            self._log(f"Turn {turn}: model finished; independent check "
                      f"{'passed' if check.passed else 'failed'}")
            if check.passed:
                return self._finish("passed", summary, check, turn)
            messages.append({
                "role": "user",
                "content": "The PawPal+ scheduler check still fails:\n- "
                           + "\n- ".join(check.problems)
                           + "\nPlease fix these, run build_and_check_plan, then summarize again.",
            })

        check = self.check_plan()
        self._log(f"Stopped after {self.max_model_turns} model turns")
        status = "passed" if check.passed else "turn_limit"
        return self._finish(status, summary, check, self.max_model_turns)

    def _finish(self, status: str, summary: str, check: PlanCheck,
                turns: int) -> AgentResult:
        self._log(f"Finished: {status}")
        return AgentResult(status, summary, check, turns, list(self.trace))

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
        try:
            if handler is None:
                raise ToolError(f"Unknown tool {block.name!r}")
            if not isinstance(block.input, dict):
                raise ToolError("Tool input must be a JSON object")
            content = handler(**block.input)
            self._log(f"Tool {block.name}({_short(block.input)}) -> ok")
            return {"type": "tool_result", "tool_use_id": block.id, "content": content}
        except (ToolError, ValueError, TypeError) as exc:
            # ValueError comes from Task's own validation (bad time, priority, ...).
            self._log(f"Tool {block.name}({_short(block.input)}) -> error: {exc}")
            return {"type": "tool_result", "tool_use_id": block.id,
                    "content": f"Error: {exc}", "is_error": True}

    def tool_add_task(self, pet_name: str, description: str, duration_minutes: int,
                      priority: str = "medium", time: str = "",
                      frequency: str = "daily") -> str:
        pet = self._find_pet(pet_name)
        if self._find_open_task(pet, description, required=False):
            raise ToolError(f"{pet.name} already has a task named {description!r}; edit it instead")
        pet.add_task(Task(description, duration_minutes, time, priority, frequency))
        return f"Added {description!r} for {pet.name}."

    def tool_edit_task(self, pet_name: str, description: str, **changes: Any) -> str:
        pet = self._find_pet(pet_name)
        task = self._find_open_task(pet, description)
        if "new_description" in changes:
            changes["description"] = changes.pop("new_description")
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

    def _log(self, message: str) -> None:
        self.trace.append(message)


def _short(data: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in data.items())

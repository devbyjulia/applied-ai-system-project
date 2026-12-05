"""AI planning agent for PawPal+, powered by Google Gemini.

The agent turns a plain-English request ("my senior cat needs meds twice a day
and I only have 45 minutes") into care tasks, then runs the real Scheduler to
check its work and revises until the plan passes:

    plan  -> the model reads the owner's pets, tasks, and time budget
    act   -> it calls tools that add, edit, or remove tasks
    check -> build_and_check_plan runs Scheduler.generate_plan + detect_conflicts
    fix   -> if the check fails, the agent is told why and gets another turn

The loop is written by hand so the code, not the model, decides when the work
is done: when the model says it's finished, the agent re-runs the check itself
and sends it back to work if the plan still fails. A hard limit on model turns
keeps a run from going on forever.

Guardrails:
    - requests that are empty or too long are rejected before any model call
    - tools only touch existing pets and cap new tasks, task length, and names
    - a tool that fails returns an error the model can fix; nothing crashes
    - if the model can't be reached, every change from the run is undone

Every step is logged to the "pawpal.agent" logger; call setup_logging() to
also write it to logs/pawpal_agent.log.

The agent talks to the model through a small "backend" (start + send), so the
loop doesn't depend on any one AI provider and tests can use a scripted fake
backend offline. GeminiBackend is the real one; create_backend() builds it
from the GEMINI_API_KEY in the environment or in a .env file.
"""
import copy
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from pawpal_system import PRIORITY_RANK, RECURRENCE_DAYS, Owner, Pet, Scheduler, Task

MODEL = "gemini-3.8-flash"    # override with PAWPAL_MODEL in .env
# Tried in order when the model is overloaded or out of quota (the model in use
# is skipped). Override with PAWPAL_FALLBACK_MODELS, comma-separated, in .env.
FALLBACK_MODELS = ["gemini-3.6-flash", "gemini-3.8-flash"]
MAX_MODEL_TURNS = 6
MAX_OUTPUT_TOKENS = 8192
API_TIMEOUT_SECONDS = 90
# The SDK retries rate limits and server errors, waiting about 2s, then 4s
# (plus a little randomness), before the agent falls back to another model.
API_ATTEMPTS = 3
API_RETRY_FIRST_WAIT_SECONDS = 2.0
API_RETRY_MAX_WAIT_SECONDS = 10.0
# Errors that mean "busy or out of quota, try later or elsewhere".
TEMPORARY_ERROR_CODES = {429, 500, 502, 503, 504}

# Guardrail limits
MAX_REQUEST_CHARS = 2000
MAX_NEW_TASKS_PER_RUN = 10
MAX_TASK_MINUTES = 240
MAX_DESCRIPTION_CHARS = 80

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"
LOG_FILE = PROJECT_DIR / "logs" / "pawpal_agent.log"
logger = logging.getLogger("pawpal.agent")

SYSTEM_PROMPT = f"""\
You are PawPal+, a pet care planning assistant. You turn the owner's request \
into care tasks for their existing pets and make sure the resulting daily plan works.

How to work:
1. Read the current pets, tasks, and time budget in the request. Each task says \
when it's next due. Only tasks due today (or overdue) go into today's plan, so a \
task due on a later date being left out of the plan is expected, not a problem.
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

# Tool definitions in plain JSON Schema; each backend converts them to its own format.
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
        },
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
        },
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
        },
    },
    {
        "name": "build_and_check_plan",
        "description": (
            "Run the PawPal+ scheduler on today's due tasks and report the plan, "
            "skipped tasks, time conflicts, minutes used, and whether the plan passes."
        ),
        "input_schema": {"type": "object", "properties": {}},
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


# ---- what the agent loop and a backend exchange ------------------------------

@dataclass
class ToolCall:
    """One tool call the model asked for."""
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class ToolResult:
    """The outcome of running a tool call, sent back to the model."""
    call: ToolCall
    content: str
    is_error: bool = False


@dataclass
class ModelTurn:
    """One reply from the model, in a provider-neutral form.

    stop is one of:
        tool_use    the model wants the tool_calls run
        end_turn    the model says it's finished
        max_tokens  the reply was cut off
        refusal     the provider blocked the request or reply for safety
        other       anything else (e.g. a malformed tool call)
    """
    text: str
    tool_calls: list[ToolCall]
    stop: str
    detail: str = ""                 # the provider's own reason, for the log
    input_tokens: int | None = None
    output_tokens: int | None = None


# ---- Gemini ------------------------------------------------------------------

class AgentUnavailable(Exception):
    """The AI planner can't run (no API key or SDK); the app should use manual mode."""


def _load_env(env_file: str | Path | None) -> None:
    """Load env_file if given; variables already set in the environment win."""
    if env_file is None:
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(env_file)


def create_client(env_file: str | Path | None = ENV_FILE) -> Any:
    """Build the Gemini API client, or raise AgentUnavailable with a message to show."""
    _load_env(env_file)
    api_key = (os.environ.get("GEMINI_API_KEY", "").strip()
               or os.environ.get("GOOGLE_API_KEY", "").strip())
    if not api_key:
        raise AgentUnavailable(
            "No Gemini API key found. Copy .env.example to .env, add your "
            "GEMINI_API_KEY, and restart the app."
        )
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise AgentUnavailable(
            "The google-genai package isn't installed. Run: pip install -r requirements.txt"
        ) from exc
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=API_TIMEOUT_SECONDS * 1000,  # milliseconds
            retry_options=types.HttpRetryOptions(
                attempts=API_ATTEMPTS,
                initial_delay=API_RETRY_FIRST_WAIT_SECONDS,
                max_delay=API_RETRY_MAX_WAIT_SECONDS,
            ),
        ),
    )


def create_backend(env_file: str | Path | None = ENV_FILE) -> "GeminiBackend":
    """Build the real Gemini backend, or raise AgentUnavailable."""
    return GeminiBackend(create_client(env_file))


class GeminiBackend:
    """Runs one conversation with a Gemini model through the google-genai SDK."""

    REFUSAL_REASONS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII",
                       "RECITATION", "MODEL_ARMOR"}

    def __init__(self, client: Any, model: str | None = None,
                 fallback_models: list[str] | None = None):
        self.client = client
        primary = model or os.environ.get("PAWPAL_MODEL", "").strip() or MODEL
        if fallback_models is None:
            configured = os.environ.get("PAWPAL_FALLBACK_MODELS", "").strip()
            fallback_models = configured.split(",") if configured else FALLBACK_MODELS
        # Primary first, then each fallback once.
        self.models = list(dict.fromkeys(
            m.strip() for m in [primary, *fallback_models] if m.strip()))
        self.model = self.models[0]
        self.history: list[Any] = []
        self.config: Any = None
        self._our_ids: set[str] = set()   # ids we made up for calls that had none

    def is_temporary_error(self, exc: Exception) -> bool:
        """True for "busy" or "out of quota" errors that another model may not have."""
        try:
            from google.genai import errors as genai_errors
        except ImportError:
            return False
        return isinstance(exc, genai_errors.APIError) and exc.code in TEMPORARY_ERROR_CODES

    def fall_back(self) -> bool:
        """Switch to the next model in the list. Stays on it for later requests,
        since a busy model usually stays busy for a while. False if none is left."""
        position = self.models.index(self.model)
        if position + 1 >= len(self.models):
            return False
        self.model = self.models[position + 1]
        return True

    def start(self, system_prompt: str, tools: list[dict[str, Any]]) -> None:
        """Begin a new conversation."""
        from google.genai import types

        self.history = []
        self._our_ids = set()
        self.config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[types.Tool(function_declarations=[_gemini_function(t) for t in tools])],
            # We run the tools ourselves, inside the agent loop.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )

    def send(self, text: str | None = None,
             tool_results: list[ToolResult] | None = None) -> ModelTurn:
        """Send tool results and/or text, and return the model's reply."""
        from google.genai import types

        parts = []
        for result in tool_results or []:
            call_id = None if result.call.id in self._our_ids else result.call.id
            payload = {"error": result.content} if result.is_error else {"result": result.content}
            parts.append(types.Part.from_function_response(
                name=result.call.name, response=payload, id=call_id))
        if text:
            parts.append(types.Part.from_text(text=text))
        self.history.append(types.Content(role="user", parts=parts))

        response = self.client.models.generate_content(
            model=self.model, contents=self.history, config=self.config)
        return self._read_response(response)

    def _read_response(self, response: Any) -> ModelTurn:
        usage = getattr(response, "usage_metadata", None)
        tokens = {
            "input_tokens": getattr(usage, "prompt_token_count", None),
            "output_tokens": getattr(usage, "candidates_token_count", None),
        }
        candidate = response.candidates[0] if response.candidates else None
        if candidate is None:
            block = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
            if block:
                return ModelTurn("", [], "refusal", f"prompt blocked: {_name(block)}", **tokens)
            return ModelTurn("", [], "other", "no reply", **tokens)

        parts = (candidate.content.parts if candidate.content else None) or []
        if parts:
            # Keep the model's reply exactly as sent, including hidden "thought
            # signatures": Gemini needs them back to keep reasoning across tool calls.
            self.history.append(candidate.content)
        text = " ".join(p.text for p in parts if p.text and not getattr(p, "thought", False)).strip()
        calls = []
        for part in parts:
            fc = part.function_call
            if fc is None:
                continue
            call_id = fc.id
            if not call_id:
                call_id = f"call_{len(self._our_ids) + 1}"
                self._our_ids.add(call_id)
            calls.append(ToolCall(call_id, fc.name, _whole_numbers(dict(fc.args or {}))))

        reason = _name(candidate.finish_reason) or "STOP"
        if reason == "STOP":
            stop = "tool_use" if calls else "end_turn"
        elif reason == "MAX_TOKENS":
            stop = "max_tokens"
        elif reason in self.REFUSAL_REASONS:
            stop = "refusal"
        else:
            stop = "other"
        return ModelTurn(text, calls, stop, reason, **tokens)


def _gemini_function(tool: dict[str, Any]) -> Any:
    from google.genai import types

    schema = tool["input_schema"]
    if not schema.get("properties"):
        return types.FunctionDeclaration(name=tool["name"], description=tool["description"])
    return types.FunctionDeclaration(
        name=tool["name"], description=tool["description"], parameters_json_schema=schema)


def _whole_numbers(args: dict[str, Any]) -> dict[str, Any]:
    """Gemini can send integers as floats (10.0); turn those back into ints."""
    return {k: int(v) if isinstance(v, float) and v.is_integer() else v
            for k, v in args.items()}


def _name(value: Any) -> str:
    """The name of an enum value like FinishReason.STOP, or the string itself."""
    if value is None:
        return ""
    return getattr(value, "name", None) or str(value)


def describe_api_error(exc: Exception) -> str:
    """Turn an error from the model call into a short message for the owner."""
    try:
        from google.genai import errors as genai_errors
    except ImportError:
        genai_errors = None
    try:
        import httpx2
    except ImportError:
        httpx2 = None

    if genai_errors is not None and isinstance(exc, genai_errors.APIError):
        code = exc.code or 0
        message = str(exc.message or exc).lower()
        if code == 400 and "api key" in message:
            return "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file."
        if code in (401, 403):
            return ("Gemini rejected the API key or it isn't allowed to use this model. "
                    "Check GEMINI_API_KEY in your .env file.")
        if code == 404:
            return "The AI planner's model wasn't found. Check PAWPAL_MODEL in your .env file."
        if code == 429:
            return ("You've hit Gemini's rate limit or free-tier quota. "
                    "Wait a minute and try again.")
        if code == 503:
            return ("Gemini is in high demand right now and couldn't take the request. "
                    "Wait a few minutes and try again.")
        if code >= 500:
            return "Gemini's service is having trouble right now. Try again in a few minutes."
    if httpx2 is not None:
        if isinstance(exc, httpx2.TimeoutException):
            return "Gemini took too long to respond. Try again."
        if isinstance(exc, httpx2.TransportError):
            return "Couldn't connect to Gemini. Check your internet connection."
    if isinstance(exc, TimeoutError):
        return "Gemini took too long to respond. Try again."
    if isinstance(exc, ConnectionError):
        return "Couldn't connect to Gemini. Check your internet connection."
    if isinstance(exc, ValueError) and "api key" in str(exc).lower():
        return "No Gemini API key found. Add GEMINI_API_KEY to your .env file."
    return "Something went wrong talking to Gemini. Details are in logs/pawpal_agent.log."


# ---- the agent -------------------------------------------------------------------

class ToolError(Exception):
    """A tool call the agent made could not be carried out; sent back to the model."""


class _StartOver(Exception):
    """The model was unavailable and the backend switched models: retry from the start."""

    def __init__(self, old_model: str, reason: str):
        super().__init__(reason)
        self.old_model = old_model
        self.reason = reason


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
        needs_attention  the model stopped early (cut off or blocked); changes kept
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
    model: str = ""                  # the model that produced this result

    @property
    def passed(self) -> bool:
        return self.status == "passed"


class PlanningAgent:
    """Plans, acts, and checks its own work against the PawPal+ scheduler."""

    def __init__(self, owner: Owner, backend: Any,
                 max_model_turns: int = MAX_MODEL_TURNS, today: date | None = None):
        self.owner = owner
        self.backend = backend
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
        while True:
            try:
                return self._run_once(request, snapshot)
            except _StartOver as retry:
                # Start over on the fallback model rather than continuing a conversation
                # another model began: its hidden reasoning data belongs to that model.
                self._restore(snapshot)
                self._log(f"{retry.old_model} is unavailable ({retry.reason}); undid this "
                          f"attempt's changes and starting over on {self.backend.model}",
                          logging.WARNING)

    def _run_once(self, request: str, snapshot: list[tuple[Pet, list[Task]]]) -> AgentResult:
        """One attempt at the request, on the backend's current model."""
        self.tasks_added = 0
        self._log(f"Model: {getattr(self.backend, 'model', '?')}")
        self.backend.start(SYSTEM_PROMPT, TOOLS)
        next_text: str | None = f"{self.describe_owner()}\n\nOwner's request: {request}"
        next_results: list[ToolResult] | None = None
        summary = ""

        for turn in range(1, self.max_model_turns + 1):
            try:
                reply = self.backend.send(text=next_text, tool_results=next_results)
            except Exception as exc:  # any failure reaching the model ends the run safely
                self._log(f"Turn {turn}: model call failed: {type(exc).__name__}: {exc}",
                          logging.ERROR, exc_info=True)
                old_model = getattr(self.backend, "model", "?")
                if self._switch_to_fallback(exc):
                    raise _StartOver(old_model, describe_api_error(exc)) from exc
                self._restore(snapshot)
                self._log("Undid all changes from this run")
                return self._finish(
                    "error",
                    f"{describe_api_error(exc)} No changes were made; "
                    "you can still add tasks by hand.",
                    turn - 1,
                )
            next_text, next_results = None, None
            self._log_reply(turn, reply)
            if reply.text:
                summary = reply.text

            if reply.stop == "tool_use":
                next_results = [self._run_tool(call) for call in reply.tool_calls]
                continue

            if reply.stop != "end_turn":
                # Cut off, blocked, or malformed: don't run anything from this turn.
                self._log(f"Turn {turn}: model stopped early ({reply.stop}: {reply.detail})",
                          logging.WARNING)
                if reply.stop == "refusal":
                    summary = ("The AI planner's safety filter blocked this request, so it "
                               "stopped. Any changes it made before that are kept; please review them.")
                else:
                    summary = ("The AI planner stopped before finishing. Any changes it "
                               "made are kept; please review them or try a shorter request.")
                return self._finish("needs_attention", summary, turn)

            # The model says it's done. Verify that ourselves rather than trusting it.
            check = self.check_plan()
            self._log(f"Turn {turn}: model finished; independent check "
                      f"{'passed' if check.passed else 'failed'}")
            if check.passed:
                return self._finish("passed", summary, turn, check)
            for problem in check.problems:
                self._log(f"  problem: {problem}", logging.WARNING)
            next_text = ("The PawPal+ scheduler check still fails:\n- "
                         + "\n- ".join(check.problems)
                         + "\nPlease fix these, run build_and_check_plan, then summarize again.")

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
        return AgentResult(status, summary, check, turns, list(self.trace), self.run_id,
                           getattr(self.backend, "model", ""))

    def _reject(self, reason: str) -> AgentResult:
        self._log(f"Rejected request: {reason}", logging.WARNING)
        return AgentResult("rejected", reason, None, 0, list(self.trace), self.run_id,
                           getattr(self.backend, "model", ""))

    def _switch_to_fallback(self, exc: Exception) -> bool:
        """For a temporary error (overloaded, out of quota), move the backend to its
        next model. Returns False if the error isn't temporary or no model is left."""
        is_temporary = getattr(self.backend, "is_temporary_error", None)
        fall_back = getattr(self.backend, "fall_back", None)
        return bool(is_temporary and fall_back and is_temporary(exc) and fall_back())

    # ---- tools ------------------------------------------------------------

    def _run_tool(self, call: ToolCall) -> ToolResult:
        """Run one tool call; any failure becomes an error result the model can fix."""
        handlers = {
            "add_task": self.tool_add_task,
            "edit_task": self.tool_edit_task,
            "remove_task": self.tool_remove_task,
            "build_and_check_plan": self.tool_build_and_check_plan,
        }
        handler = handlers.get(call.name)
        args = call.args if isinstance(call.args, dict) else {}
        try:
            if handler is None:
                raise ToolError(f"Unknown tool {call.name!r}")
            if not isinstance(call.args, dict):
                raise ToolError("Tool input must be a JSON object")
            content = handler(**args)
            self._log(f"Tool {call.name}({_short(args)}) -> ok")
            return ToolResult(call, content)
        except (ToolError, ValueError, TypeError) as exc:
            # ValueError comes from Task's own validation (bad time, priority, ...).
            self._log(f"Tool {call.name}({_short(args)}) -> error: {exc}", logging.WARNING)
            return ToolResult(call, f"Error: {exc}", is_error=True)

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
        today = self.today or date.today()
        lines = [f"Owner: {self.owner.name}",
                 f"Today: {today:%A %B %d, %Y}",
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
                             f"{t.priority} priority, {t.time or 'anytime'}, {t.frequency}, "
                             f"{self._due_text(t)}")
        return "\n".join(lines)

    def _due_text(self, task: Task) -> str:
        """When a task is due, in words the model can't misread (full date with year)."""
        today = self.today or date.today()
        if task.due_date is None or task.due_date == today:
            return "due today"
        if task.due_date < today:
            return f"overdue since {task.due_date:%A %B %d, %Y} (due today)"
        return f"next due {task.due_date:%A %B %d, %Y} (not in today's plan)"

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

    def _log_reply(self, turn: int, reply: ModelTurn) -> None:
        """Log what the model asked for and, when known, the tokens used."""
        message = f"Turn {turn}: stop={reply.stop}"
        if reply.detail:
            message += f" ({reply.detail})"
        if reply.tool_calls:
            message += f", tools={', '.join(c.name for c in reply.tool_calls)}"
        if reply.input_tokens is not None:
            message += f", tokens in={reply.input_tokens} out={reply.output_tokens}"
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

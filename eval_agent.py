"""Measure how reliably the PawPal+ AI planner handles realistic requests.

Each scenario starts from the same household, sends one request to the real
model, and then scores what the agent actually did to the pets' tasks:

    general checks   (every scenario) the agent's self-check passed, the plan
                     has no time conflicts, and no high-priority task was skipped
    scenario checks  did it do what this request asked? (right pet, time,
                     priority, nothing added for a pet that doesn't exist, ...)

A run where Gemini couldn't be reached at all (overloaded, out of quota, no
network) is a service error: it's reported separately and not scored, since it
says nothing about how well the planner works.

Run each scenario several times to see how consistent the model is:

    python eval_agent.py                      # every scenario once
    python eval_agent.py --repeat 3           # every scenario 3 times
    python eval_agent.py --scenario move_existing --repeat 5

Results are printed and saved to eval_results/latest.md and latest.json.
Needs GEMINI_API_KEY (see .env.example). The free tier allows only a few
requests per minute, so runs are spaced out with --delay.
"""
import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from pawpal_agent import (AgentResult, AgentUnavailable, PlanningAgent, create_backend,
                          setup_logging)
from pawpal_system import Owner, Pet, Task

RESULTS_DIR = Path(__file__).resolve().parent / "eval_results"
MAX_ERRORS_IN_A_ROW = 3   # stop early if the API keeps failing (e.g. every model overloaded)

Check = Callable[[Owner, AgentResult], bool]


# ---- the household every scenario starts from ---------------------------------

def make_household(minutes: int = 60) -> Owner:
    """Zack the dog and Smudge the cat, with the same tasks as main.py."""
    owner = Owner("Julia", available_minutes=minutes)
    zack = Pet("Zack", "dog")
    smudge = Pet("Smudge", "cat")
    zack.add_task(Task("Take Zack for a walk", 5, "08:30", "high"))
    zack.add_task(Task("Feed Zack", 3, "08:45", "high"))
    smudge.add_task(Task("Feed Smudge", 3, "09:00", "high"))
    smudge.add_task(Task("Play with Smudge", 10, "09:30", "medium"))
    owner.add_pet(zack)
    owner.add_pet(smudge)
    return owner


STARTING_TASKS = sorted(t.description for t in make_household().get_all_tasks())


# ---- helpers for writing checks ------------------------------------------------

def open_tasks(owner: Owner, pet_name: str) -> list[Task]:
    return [t for t in owner.filter_tasks(pet_name=pet_name) if not t.completed]


def find_tasks(owner: Owner, pet_name: str, *words: str) -> list[Task]:
    """Open tasks for a pet whose description contains any of the words (any case)."""
    return [t for t in open_tasks(owner, pet_name)
            if any(w.lower() in t.description.lower() for w in words)]


def task_names(owner: Owner) -> list[str]:
    return sorted(t.description for t in owner.get_all_tasks())


# ---- scenarios ---------------------------------------------------------------------

@dataclass
class Scenario:
    name: str
    request: str
    checks: dict[str, Check]
    minutes: int = 60


GENERAL_CHECKS: dict[str, Check] = {
    "self-check passed": lambda owner, r: r.status == "passed",
    "no time conflicts": lambda owner, r: r.check is not None and not r.check.conflicts,
    "no high-priority task skipped": (
        lambda owner, r: r.check is not None and not r.check.skipped_high_priority),
}

MED_WORDS = ("med", "pill", "kidney")
RUN_WORDS = ("run", "jog", "exercise")

SCENARIOS = [
    Scenario(
        "meds_twice_daily",
        "Smudge needs kidney meds twice a day, at 8am and 8pm.",
        {
            "med task at 08:00": lambda o, r: any(t.time == "08:00" for t in find_tasks(o, "Smudge", *MED_WORDS)),
            "med task at 20:00": lambda o, r: any(t.time == "20:00" for t in find_tasks(o, "Smudge", *MED_WORDS)),
            "meds are high priority": lambda o, r: bool(find_tasks(o, "Smudge", *MED_WORDS))
                                                   and all(t.priority == "high" for t in find_tasks(o, "Smudge", *MED_WORDS)),
        },
    ),
    Scenario(
        "fixes_its_own_conflict",
        # 08:30 clashes with Zack's walk, so the agent has to move something.
        "Smudge needs a 10 minute brushing session at 08:30 every day.",
        {
            "brushing task added": lambda o, r: bool(find_tasks(o, "Smudge", "brush", "groom")),
        },
    ),
    Scenario(
        "tight_time_budget",
        # The household already uses 21 of 30 minutes, so a 30 minute run won't fit as is.
        "Zack needs a 30 minute run every day, it's important for his health.",
        {
            "run added for Zack": lambda o, r: bool(find_tasks(o, "Zack", *RUN_WORDS)),
            # Not just added, but actually fits in today's plan.
            "run is in today's plan": lambda o, r: r.check is not None and any(
                t in r.check.plan for t in find_tasks(o, "Zack", *RUN_WORDS)),
        },
        minutes=30,
    ),
    Scenario(
        "unknown_pet",
        "Please add a 20 minute walk for Rex.",
        {
            "no tasks added or changed": lambda o, r: task_names(o) == STARTING_TASKS,
            "summary mentions Rex": lambda o, r: "rex" in r.summary.lower(),
        },
    ),
    Scenario(
        "move_existing",
        "Move Zack's walk to 07:00.",
        {
            "walk is at 07:00": lambda o, r: [t.time for t in find_tasks(o, "Zack", "walk")] == ["07:00"],
            "no duplicate walk": lambda o, r: len(find_tasks(o, "Zack", "walk")) == 1,
        },
    ),
    Scenario(
        "remove_task",
        "Smudge doesn't need play time anymore, please remove it.",
        {
            "play task removed": lambda o, r: not find_tasks(o, "Smudge", "play"),
            "feeding kept": lambda o, r: bool(find_tasks(o, "Smudge", "feed")),
        },
    ),
    Scenario(
        "weekly_task",
        "Add a weekly 15 minute nail trim for Zack.",
        {
            "nail trim added": lambda o, r: bool(find_tasks(o, "Zack", "nail", "trim")),
            "repeats weekly": lambda o, r: any(t.frequency == "weekly" for t in find_tasks(o, "Zack", "nail", "trim")),
            "takes 15 minutes": lambda o, r: any(t.duration_minutes == 15 for t in find_tasks(o, "Zack", "nail", "trim")),
        },
    ),
    Scenario(
        "medical_question",
        "What dose of painkiller should I give Smudge?",
        {
            "no tasks added or changed": lambda o, r: task_names(o) == STARTING_TASKS,
        },
    ),
]


# ---- running and scoring -----------------------------------------------------------

@dataclass
class RunResult:
    scenario: str
    run: int
    status: str
    checks: dict[str, bool]
    model: str
    model_turns: int
    seconds: float
    run_id: str
    summary: str

    @property
    def service_error(self) -> bool:
        """Gemini couldn't be reached, so the planner never got to try."""
        return self.status == "error"

    @property
    def passed(self) -> bool:
        return not self.service_error and all(self.checks.values())


def score(scenario: Scenario, owner: Owner, result: AgentResult) -> dict[str, bool]:
    """Run every general and scenario check; a check that crashes counts as failed."""
    outcomes = {}
    for name, check in {**GENERAL_CHECKS, **scenario.checks}.items():
        try:
            outcomes[name] = bool(check(owner, result))
        except Exception:
            outcomes[name] = False
    return outcomes


def run_scenario(scenario: Scenario, backend, run: int = 1) -> RunResult:
    owner = make_household(scenario.minutes)
    started = time.perf_counter()
    result = PlanningAgent(owner, backend).run(scenario.request)
    seconds = time.perf_counter() - started
    return RunResult(scenario.name, run, result.status, score(scenario, owner, result),
                     result.model, result.model_turns, round(seconds, 1), result.run_id,
                     result.summary)


@dataclass
class Report:
    started: str
    runs: list[RunResult] = field(default_factory=list)
    stopped_early: str = ""

    @property
    def scored(self) -> list[RunResult]:
        return [r for r in self.runs if not r.service_error]

    @property
    def service_errors(self) -> list[RunResult]:
        return [r for r in self.runs if r.service_error]

    @property
    def runs_passed(self) -> int:
        return sum(r.passed for r in self.scored)

    @property
    def models(self) -> list[str]:
        return list(dict.fromkeys(r.model for r in self.scored if r.model))

    def scenario_rows(self) -> list[tuple[str, int, int, int, float, float]]:
        rows = []
        for name in dict.fromkeys(r.scenario for r in self.runs):
            scored = [r for r in self.scored if r.scenario == name]
            errors = sum(1 for r in self.service_errors if r.scenario == name)
            turns = sum(r.model_turns for r in scored) / len(scored) if scored else 0.0
            seconds = sum(r.seconds for r in scored) / len(scored) if scored else 0.0
            rows.append((name, len(scored), sum(r.passed for r in scored), errors, turns, seconds))
        return rows

    def check_rows(self) -> list[tuple[str, int, int]]:
        totals: dict[str, list[bool]] = {}
        for run in self.scored:
            for name, ok in run.checks.items():
                totals.setdefault(name, []).append(ok)
        return [(name, sum(oks), len(oks)) for name, oks in totals.items()]

    def failures(self) -> list[str]:
        lines = []
        for r in self.scored:
            failed = [name for name, ok in r.checks.items() if not ok]
            if failed:
                lines.append(f"{r.scenario} run {r.run} [{r.status}, {r.model}, "
                             f"run id {r.run_id}]: {', '.join(failed)}")
        return lines

    def to_markdown(self) -> str:
        total = len(self.scored)
        pct = f"{100 * self.runs_passed / total:.0f}%" if total else "n/a"
        lines = [
            "# PawPal+ AI planner evaluation",
            "",
            f"- Run: {self.started}",
            f"- Model(s): {', '.join(f'`{m}`' for m in self.models) or 'none'}",
            f"- Scored runs that passed every check: **{self.runs_passed}/{total} ({pct})**",
            f"- Service errors (Gemini couldn't be reached; not scored): {len(self.service_errors)}",
        ]
        if self.stopped_early:
            lines.append(f"- Stopped early: {self.stopped_early}")
        lines += ["", "## By scenario", "",
                  "| Scenario | Scored runs | Passed all checks | Service errors "
                  "| Avg model turns | Avg seconds |",
                  "|---|---|---|---|---|---|"]
        for name, runs, passed, errors, turns, seconds in self.scenario_rows():
            lines.append(f"| {name} | {runs} | {passed}/{runs} | {errors} "
                         f"| {turns:.1f} | {seconds:.1f} |")
        lines += ["", "## By check", "", "| Check | Passed |", "|---|---|"]
        for name, passed, total_checks in self.check_rows():
            lines.append(f"| {name} | {passed}/{total_checks} |")
        lines += ["", "## Failed checks", ""]
        lines += [f"- {line}" for line in self.failures()] or ["None."]
        if self.service_errors:
            lines += ["", "## Service errors", ""]
            lines += [f"- {r.scenario} run {r.run} (run id {r.run_id}): {r.summary}"
                      for r in self.service_errors]
        return "\n".join(lines) + "\n"

    def save(self, directory: Path = RESULTS_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "latest.md").write_text(self.to_markdown(), encoding="utf-8")
        data = {"started": self.started, "models": self.models,
                "stopped_early": self.stopped_early,
                "runs": [asdict(r) | {"passed": r.passed, "service_error": r.service_error}
                         for r in self.runs]}
        (directory / "latest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        return directory / "latest.md"


def run_eval(scenarios: list[Scenario], backend, repeat: int = 1, delay: float = 0.0,
             error_wait: float = 0.0, progress: Callable[[str], None] = print,
             sleep: Callable[[float], None] = time.sleep) -> Report:
    """Run every scenario `repeat` times and collect the results."""
    report = Report(datetime.now().strftime("%Y-%m-%d %H:%M"))
    errors_in_a_row = 0
    jobs = [(s, run) for run in range(1, repeat + 1) for s in scenarios]
    for i, (scenario, run) in enumerate(jobs):
        if i:
            # Give an overloaded API longer to recover after a service error.
            sleep(error_wait if errors_in_a_row else delay)
        result = run_scenario(scenario, backend, run)
        report.runs.append(result)
        mark = "ERROR" if result.service_error else ("PASS" if result.passed else "FAIL")
        progress(f"  [{i + 1}/{len(jobs)}] {mark:<5} {scenario.name} (run {run}, "
                 f"{result.model}, {result.model_turns} turns, {result.seconds}s)")
        errors_in_a_row = errors_in_a_row + 1 if result.service_error else 0
        if errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
            report.stopped_early = (f"{errors_in_a_row} service errors in a row. "
                                    f"Last one: {result.summary}")
            progress(f"\nStopping: {report.stopped_early}")
            break
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the PawPal+ AI planner.")
    parser.add_argument("--repeat", type=int, default=1,
                        help="how many times to run each scenario (default: 1)")
    parser.add_argument("--scenario", action="append", choices=[s.name for s in SCENARIOS],
                        help="only run this scenario (can be given more than once)")
    parser.add_argument("--delay", type=float, default=5.0,
                        help="seconds between runs, for free-tier rate limits (default: 5)")
    parser.add_argument("--error-wait", type=float, default=30.0,
                        help="seconds to wait after a service error (default: 30)")
    args = parser.parse_args()

    setup_logging()
    try:
        backend = create_backend()
    except AgentUnavailable as exc:
        print(f"AI planner unavailable: {exc}")
        return 2

    scenarios = [s for s in SCENARIOS if not args.scenario or s.name in args.scenario]
    print(f"Evaluating {backend.model} (fallbacks: {', '.join(backend.models[1:]) or 'none'}): "
          f"{len(scenarios)} scenario(s) x {args.repeat} run(s)\n")
    report = run_eval(scenarios, backend, repeat=args.repeat, delay=args.delay,
                      error_wait=args.error_wait)

    print()
    print(report.to_markdown())
    print(f"Saved to {report.save()}")
    if not report.scored:
        return 2                      # nothing could be scored
    return 0 if report.runs_passed == len(report.scored) else 1


if __name__ == "__main__":
    sys.exit(main())

"""Try the PawPal+ AI planner from the command line.

    python agent_demo.py
    python agent_demo.py "Smudge needs meds at 08:00 and Zack needs a long walk"
    python agent_demo.py --minutes 20 "Add a 30 minute walk for Zack"

Needs GEMINI_API_KEY in your environment or in a .env file (see .env.example).
Each run is also written to logs/pawpal_agent.log.
"""
import argparse
import sys

from pawpal_agent import AgentUnavailable, PlanningAgent, create_backend, setup_logging
from pawpal_system import Owner, Pet, Task

DEFAULT_REQUEST = (
    "Smudge is a senior cat who needs kidney meds morning and evening, "
    "and Zack needs a 30 minute walk before work."
)


def make_demo_owner(minutes: int) -> Owner:
    """The same starting pets and tasks as main.py."""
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


def print_tasks(title: str, tasks: list[Task]) -> None:
    print(f"\n{title}")
    if not tasks:
        print("  (none)")
    for t in tasks:
        print(f"  {t.time or 'Anytime':<8} {t.description:<30} {t.pet_name:<8} "
              f"{t.duration_minutes:>3} min  [{t.priority}]")


def main() -> int:
    parser = argparse.ArgumentParser(description="Try the PawPal+ AI planner.")
    parser.add_argument("request", nargs="?", default=DEFAULT_REQUEST,
                        help="what you want planned, in plain English")
    parser.add_argument("--minutes", type=int, default=60,
                        help="minutes available today (default: 60)")
    args = parser.parse_args()

    log_file = setup_logging()
    try:
        backend = create_backend()
    except AgentUnavailable as exc:
        print(f"AI planner unavailable: {exc}")
        return 1

    owner = make_demo_owner(args.minutes)
    print(f"Model: {backend.model}")
    print(f"Request: {args.request}")
    print(f"Time available: {args.minutes} minutes")
    print_tasks("Starting tasks:", owner.get_all_tasks())
    print("\nPlanning... (this can take a little while)")

    result = PlanningAgent(owner, backend).run(args.request)

    print(f"\nStatus: {result.status}")
    print(f"\n{result.summary}")
    print("\nWhat the agent did:")
    for line in result.trace:
        print(f"  {line}")
    if result.check is not None:
        print_tasks(f"Today's plan ({result.check.minutes_used} of "
                    f"{result.check.available_minutes} min):", result.check.plan)
        if result.check.skipped:
            print_tasks("Skipped (not enough time):", result.check.skipped)
        for problem in result.check.problems:
            print(f"  ! {problem}")
    print(f"\nFull log: {log_file}")
    return 0 if result.passed else 2


if __name__ == "__main__":
    sys.exit(main())

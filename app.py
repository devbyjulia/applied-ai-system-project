from datetime import date

import streamlit as st
from pawpal_system import Owner, Task, Pet, Scheduler
from pawpal_agent import (MAX_REQUEST_CHARS, AgentResult, AgentUnavailable, PlanningAgent,
                          create_backend, setup_logging)

st.set_page_config(page_title="PawPal+", page_icon="🐾", layout="centered")
setup_logging()  # AI planner steps go to logs/pawpal_agent.log

PRIORITY_BADGE = {"high": "🔴 High", "medium": "🟡 Medium", "low": "🟢 Low"}

AI_STATUS = {
    "passed": (st.success, "✅ Plan updated and checked: no time conflicts, and every "
                           "high-priority task fits."),
    "needs_attention": (st.warning, "⚠️ The AI planner stopped early. Review the tasks below."),
    "turn_limit": (st.warning, "⚠️ The AI planner couldn't fix every problem. "
                               "Review the tasks below."),
    "error": (st.error, "❌ The AI planner couldn't finish."),
    "rejected": (st.info, "✏️ Please adjust your request."),
}


DATE_FORMAT = "%a %b %d"   # e.g. "Thu Dec 10"


def due_label(task: Task, today: date | None = None) -> str:
    """When an open task is due: 'Today', 'Overdue (Mon Nov 30)', or a future date."""
    if task.completed:
        return "—"
    today = today or date.today()
    if task.due_date is None or task.due_date == today:
        return "Today"
    if task.due_date < today:
        return f"Overdue ({task.due_date:{DATE_FORMAT}})"
    return f"{task.due_date:{DATE_FORMAT}}"


def status_label(task: Task) -> str:
    if not task.completed:
        return "⏳ Pending"
    if task.last_completed is None:
        return "✅ Done"
    return f"✅ Done {task.last_completed:{DATE_FORMAT}}"


def by_due_date(tasks: list[Task], today: date | None = None) -> list[Task]:
    """Open tasks first, soonest due first (overdue on top), then by start time."""
    today = today or date.today()
    return sorted(tasks, key=lambda t: (t.completed, t.due_date or today, t.time or "99:99"))


def task_rows(tasks: list[Task], show_status: bool = False) -> list[dict]:
    """Turn tasks into readable table rows."""
    rows = []
    for t in tasks:
        row = {"Due": due_label(t)} if show_status else {}
        row |= {
            "Time": t.time or "Anytime",
            "Pet": t.pet_name,
            "Task": t.description,
            "Minutes": t.duration_minutes,
            "Priority": PRIORITY_BADGE[t.priority],
            "Repeats": t.frequency,
        }
        if show_status:
            row["Status"] = status_label(t)
        rows.append(row)
    return rows


def show_conflicts(conflicts: list[str]) -> None:
    """Show each time clash as a warning, with a tip for fixing it."""
    if not conflicts:
        return
    for message in conflicts:
        st.warning(message, icon="⚠️")
    st.caption("💡 Tip: you can only be in one place at a time. Move one of these "
               "tasks to a different start time, or leave its time blank so it "
               "can happen whenever you're free.")


def pick_task(label: str, tasks: list[Task]) -> Task:
    """Let the owner choose one of these tasks.

    The selectbox holds list positions rather than Task objects: Streamlit can
    hand back a copy of an object option, and a copy isn't found in pet.tasks.
    """
    index = st.selectbox(
        label,
        range(len(tasks)),
        format_func=lambda i: f"{tasks[i].time or 'Anytime'} · "
                              f"{tasks[i].description} ({tasks[i].pet_name})",
    )
    return tasks[index]


PRIORITIES = ["low", "medium", "high"]
FREQUENCIES = ["daily", "weekly"]
FIELD_LABELS = {"description": "title", "duration_minutes": "minutes", "priority": "priority",
                "time": "start time", "frequency": "repeats"}


def edit_task_form(owner: Owner, task: Task) -> None:
    """A form filled in with the task's current values; saves only what changed."""
    # Keys include the task's id so the form refills when a different task is picked.
    key = f"edit_{id(task)}"
    with st.form(key):
        new_title = st.text_input("Task title", value=task.description, key=f"{key}_title")
        col1, col2 = st.columns(2)
        with col1:
            new_duration = st.number_input(
                "Duration (minutes)", min_value=1, max_value=max(240, task.duration_minutes),
                value=task.duration_minutes, key=f"{key}_duration")
        with col2:
            new_priority = st.selectbox("Priority", PRIORITIES,
                                        index=PRIORITIES.index(task.priority),
                                        key=f"{key}_priority")
        col3, col4 = st.columns(2)
        with col3:
            new_time = st.text_input("Start time (HH:MM, blank for any time)",
                                     value=task.time, key=f"{key}_time")
        with col4:
            new_frequency = st.selectbox("Repeats", FREQUENCIES,
                                         index=FREQUENCIES.index(task.frequency),
                                         key=f"{key}_frequency")
        saved = st.form_submit_button("💾 Save changes")
    if not saved:
        return

    pet = next(p for p in owner.pets if task in p.tasks)
    new_values = {
        "description": new_title.strip(),
        "duration_minutes": int(new_duration),
        "priority": new_priority,
        "time": new_time.strip(),
        "frequency": new_frequency,
    }
    changes = {k: v for k, v in new_values.items() if getattr(task, k) != v}
    if not changes:
        st.info("Nothing changed.")
        return
    if not new_values["description"]:
        st.error("The task title can't be empty.")
        return
    if "description" in changes and any(
        other is not task and not other.completed
        and other.description.lower() == new_values["description"].lower()
        for other in pet.tasks
    ):
        st.error(f"{pet.name} already has a task named '{new_values['description']}'.")
        return

    old_values = {k: getattr(task, k) for k in changes}
    try:
        pet.edit_task(task, **changes)  # checks every value before changing anything
    except ValueError as e:
        st.error(str(e))
        return
    summary = ", ".join(
        f"{FIELD_LABELS[k]} {old_values[k] or 'anytime'} → {changes[k] or 'anytime'}"
        for k in changes
    )
    st.session_state.flash = f"Updated '{task.description}' for {pet.name}: {summary}."
    st.rerun()  # refresh the tables and conflict warnings


def get_ai_backend():
    """The Gemini backend for this session; raises AgentUnavailable if there's no key.

    A failure isn't cached, so adding a key to .env works on the next rerun.
    """
    if st.session_state.get("ai_backend") is None:
        st.session_state.ai_backend = create_backend()
    return st.session_state.ai_backend


def show_ai_result(result: AgentResult) -> None:
    """Show what the AI planner did, and how it got there."""
    show, headline = AI_STATUS.get(result.status, (st.info, result.status))
    show(headline)
    if result.summary:
        st.markdown(result.summary)
    if result.check is not None and result.check.problems:
        st.markdown("**Still needs fixing:**\n" + "\n".join(f"- {p}" for p in result.check.problems))
    with st.expander("🔍 How the AI built this plan"):
        st.caption(f"Run {result.run_id} · {result.model or 'unknown model'} · "
                   f"{result.model_turns} model turn(s) · full details in logs/pawpal_agent.log")
        st.code("\n".join(result.trace), language=None)

st.title("🐾 PawPal+")

st.markdown(
    """
Welcome to the PawPal+ app.
PawPal+ is a Streamlit app that helps a pet owner plan care tasks for their pet.
"""


)

with st.expander("Scenario", expanded=True):
    st.markdown(
        """
**PawPal+** is a pet care planning assistant. It helps a pet owner plan care tasks
for their pet(s) based on constraints like time, priority, and preferences.

You will design and implement the scheduling logic and connect it to this Streamlit UI.
"""
    )

with st.expander("What you need to build", expanded=True):
    st.markdown(
        """
At minimum, your system should:
- Represent pet care tasks (what needs to happen, how long it takes, priority)
- Represent the pet and the owner (basic info and preferences)
- Build a plan/schedule for a day that chooses and orders tasks based on constraints
- Explain the plan (why each task was chosen and when it happens)
"""
    )

st.divider()

st.subheader("Add Owner and Pets")
owner_name = st.text_input("Enter your name", placeholder="Julia")

if "owner" not in st.session_state:
    st.session_state.owner = Owner(owner_name)
owner = st.session_state.owner

owner.name = owner_name
owner.available_minutes = int(st.number_input(
    "Minutes available for pet care today", min_value=5, max_value=720,
    value=owner.available_minutes, step=5,
))
scheduler = Scheduler(owner)

pet_name = st.text_input("Enter pet name", placeholder="Smudge")
species = st.text_input("Enter pet species", placeholder="cat")
if st.button("Add pet"):
    # The grey "Smudge" / "cat" text is only a placeholder; an untouched box is empty.
    new_name, new_species = pet_name.strip(), species.strip()
    if not new_name:
        st.error("Please type a pet name before adding the pet.")
    elif any(p.name.lower() == new_name.lower() for p in owner.pets):
        st.error(f"You already have a pet named {new_name}.")
    else:
        owner.add_pet(Pet(new_name, new_species or "pet"))
        st.success(f"Added {new_name}.")

st.divider()

# This section comes before the task tables so anything the AI planner adds
# shows up in them on the same run.
st.subheader("✨ Plan with AI")
st.caption("Describe what your pets need in plain English. The AI planner adds or "
           "changes tasks, runs the scheduler to check its own work, and fixes time "
           "conflicts before it finishes. You can still edit anything it adds below.")

try:
    ai_backend = get_ai_backend()
except AgentUnavailable as exc:
    ai_backend = None
    st.info(f"🔌 The AI planner is off. {exc}\n\nYou can still add tasks by hand below.")

if ai_backend is not None:
    if not owner.pets:
        st.info("Add a pet above, then describe what it needs.")
    else:
        with st.form("ai_form"):
            ai_request = st.text_area(
                "What do your pets need?",
                placeholder="e.g. Smudge needs kidney meds morning and evening, and "
                            "Zack needs a 30 minute walk before work.",
                max_chars=MAX_REQUEST_CHARS,
            )
            ai_submitted = st.form_submit_button("✨ Plan with AI")
        if ai_submitted:
            with st.spinner("Planning and checking your schedule..."):
                st.session_state.ai_result = PlanningAgent(owner, ai_backend).run(ai_request)
        st.caption(f"Model: {ai_backend.model}")

if st.session_state.get("ai_result") is not None:
    show_ai_result(st.session_state.ai_result)

st.divider()

st.markdown("### Tasks")
st.caption("Add care tasks for each pet. These feed into the scheduler below.")

if not owner.pets:
    st.info("Add a pet above before adding tasks.")
else:
    pet_names = [p.name for p in owner.pets]
    chosen_pet = st.selectbox("For which pet?", pet_names)
    pet = owner.pets[pet_names.index(chosen_pet)]

    col1, col2, col3 = st.columns(3)
    with col1:
        task_title = st.text_input("Task title", value="Morning walk")
    with col2:
        duration = st.number_input("Duration (minutes)", min_value=1, max_value=240, value=20)
    with col3:
        priority = st.selectbox("Priority", ["low", "medium", "high"], index=2)

    col4, col5 = st.columns(2)
    with col4:
        start_time = st.text_input("Start time (HH:MM, optional)", placeholder="08:00")
    with col5:
        frequency = st.selectbox("Repeats", ["daily", "weekly"])

    if st.button("Add task"):
        try:
            pet.add_task(Task(task_title, int(duration), time=start_time.strip(),
                              priority=priority, frequency=frequency))
            st.success(f"Added '{task_title}' for {pet.name}.")
        except ValueError as e:
            st.error(str(e))

    if owner.get_all_tasks():
        st.write("Current tasks:")
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            pet_filter = st.selectbox("Show pet", ["All"] + pet_names)
        with filter_col2:
            status_filter = st.selectbox("Show status", ["All", "Pending", "Done"])

        filtered_tasks = owner.filter_tasks(
            pet_name=None if pet_filter == "All" else pet_filter,
            completed={"All": None, "Pending": False, "Done": True}[status_filter],
        )
        if filtered_tasks:
            st.table(task_rows(by_due_date(filtered_tasks), show_status=True))
        else:
            st.info("No tasks match these filters.")

        # Warn early, before the owner builds a schedule.
        show_conflicts(scheduler.detect_conflicts(owner.filter_tasks(completed=False)))

        st.markdown("#### Mark a task complete")
        if "flash" in st.session_state:
            st.success(st.session_state.pop("flash"))

        due_now = scheduler.sort_by_time(
            [t for t in owner.get_all_tasks() if t.is_due_today()]
        )
        if due_now:
            to_complete = pick_task("Which task did you finish?", due_now)
            if st.button("✅ Mark complete"):
                done_pet = next(p for p in owner.pets if to_complete in p.tasks)
                next_task = done_pet.complete_task(to_complete)
                st.session_state.flash = (
                    f"Nice! '{to_complete.description}' for {done_pet.name} is done. "
                    f"Next {next_task.frequency} occurrence is due "
                    f"{next_task.due_date:{DATE_FORMAT}}."
                )
                st.rerun()  # refresh the tables so the task shows as Done
        else:
            st.caption("🎉 Nothing is due right now.")

        open_tasks = scheduler.sort_by_time(owner.filter_tasks(completed=False))

        st.markdown("#### Edit a task")
        if open_tasks:
            edit_task_form(owner, pick_task("Which task do you want to change?", open_tasks))
        else:
            st.caption("No open tasks to edit.")

        st.markdown("#### Remove a task")
        if open_tasks:
            to_remove = pick_task("Which task should be removed?", open_tasks)
            if st.button("🗑️ Remove task"):
                removed_from = next(p for p in owner.pets if to_remove in p.tasks)
                removed_from.remove_task(to_remove)
                st.session_state.flash = (
                    f"Removed '{to_remove.description}' for {removed_from.name}."
                )
                st.rerun()
        else:
            st.caption("No open tasks to remove.")
    else:
        st.info("No tasks yet. Add one above.")

st.divider()

st.subheader("Build Schedule")
st.caption("High-priority tasks are picked first to fit your available time, "
           "then the plan is shown in start-time order.")

if st.button("Generate schedule"):
    plan = scheduler.generate_plan()
    if not plan and not scheduler.skipped:
        st.info("No tasks are due today. Enjoy the time off! 🐾")
    else:
        used = sum(t.duration_minutes for t in plan)
        if plan:
            st.success(f"Scheduled {len(plan)} task(s) using {used} of "
                       f"{owner.available_minutes} minutes.")
            st.table(task_rows(plan))
        else:
            st.error("None of today's tasks fit in your available time.")

        show_conflicts(scheduler.detect_conflicts())

        if scheduler.skipped:
            st.warning(f"⏭️ {len(scheduler.skipped)} task(s) didn't fit and were skipped. "
                       "Add more available minutes or shorten a task to include them.")
            st.table(task_rows(scheduler.skipped))

        with st.expander("Why this plan?"):
            st.text(scheduler.explain_plan())

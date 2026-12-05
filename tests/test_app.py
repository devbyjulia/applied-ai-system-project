"""Tests for the Streamlit app, run headless with Streamlit's AppTest.

The AI planner uses the scripted FakeBackend from test_agent.py, so these
tests need no API key and make no network calls.
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import pawpal_agent
from pawpal_agent import AgentUnavailable
from pawpal_system import Owner, Pet, Task
from test_agent import BrokenBackend, FakeBackend, reply, text, tool_call

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def make_owner():
    owner = Owner("Julia", available_minutes=60)
    zack = Pet("Zack", "dog")
    zack.add_task(Task("Feed Zack", 5, "08:00", "high"))
    owner.add_pet(zack)
    owner.add_pet(Pet("Smudge", "cat"))
    return owner


@pytest.fixture
def start_app(monkeypatch):
    """Start the app with a given owner and AI backend (or a factory that raises)."""
    monkeypatch.setattr(pawpal_agent, "setup_logging", lambda *args, **kwargs: None)

    def start(owner, backend=None, error=None):
        def fake_create_backend():
            if error is not None:
                raise error
            return backend
        monkeypatch.setattr(pawpal_agent, "create_backend", fake_create_backend)
        at = AppTest.from_file(APP, default_timeout=30)
        at.session_state["owner"] = owner
        at.run()
        assert not at.exception
        return at
    return start


def button(at, label):
    return next(b for b in at.button if b.label == label)


def selectbox(at, label):
    return next(s for s in at.selectbox if s.label == label)


def all_text(elements):
    return " ".join(str(e.value) for e in elements)


def plan_with_ai(at, request):
    at.text_area[0].input(request)
    button(at, "✨ Plan with AI").click()
    at.run()
    assert not at.exception


def test_without_api_key_app_falls_back_to_manual_mode(start_app):
    at = start_app(make_owner(), error=AgentUnavailable("No Gemini API key found."))

    assert "The AI planner is off. No Gemini API key found." in all_text(at.info)
    assert not any(b.label == "✨ Plan with AI" for b in at.button)
    assert button(at, "Add task")  # manual task entry still works


def test_ai_planner_asks_for_a_pet_first(start_app):
    at = start_app(Owner("Julia"), backend=FakeBackend())

    assert "Add a pet above, then describe what it needs." in all_text(at.info)


def test_ai_planner_adds_tasks_and_shows_its_work(start_app):
    owner = make_owner()
    backend = FakeBackend(
        reply(tool_call("add_task", "t1", pet_name="Smudge", description="Give Smudge meds",
                        duration_minutes=2, priority="high", time="08:30", frequency="daily")),
        reply(tool_call("build_and_check_plan", "t2")),
        reply(text("Added Smudge's meds at 08:30.")),
    )
    at = start_app(owner, backend=backend)

    plan_with_ai(at, "Smudge needs meds at 8:30")

    assert backend.sends[0]["text"].endswith("Owner's request: Smudge needs meds at 8:30")
    assert [t.description for t in owner.pets[1].tasks] == ["Give Smudge meds"]
    assert "Plan updated and checked" in all_text(at.success)
    assert "Added Smudge's meds at 08:30." in all_text(at.markdown)
    trace = all_text(at.code)
    assert "Tool add_task(" in trace and "independent check passed" in trace
    assert "Give Smudge meds" in str(at.table[0].value)  # shows in the task table right away


def test_ai_result_stays_on_screen_after_other_changes(start_app):
    backend = FakeBackend(reply(text("Nothing to change.")))
    at = start_app(make_owner(), backend=backend)
    plan_with_ai(at, "Anything to do?")

    selectbox(at, "Show status").select("Pending").run()  # changing a filter reruns the app

    assert "Plan updated and checked" in all_text(at.success)


def test_ai_planner_error_is_shown_without_crashing(start_app):
    owner = make_owner()
    at = start_app(owner, backend=BrokenBackend())

    plan_with_ai(at, "Plan my day")

    assert "The AI planner couldn't finish." in all_text(at.error)
    assert "Couldn't connect to Gemini" in all_text(at.markdown)
    assert [t.description for t in owner.get_all_tasks()] == ["Feed Zack"]


def test_remove_task_button_removes_the_chosen_task(start_app):
    owner = make_owner()
    owner.pets[1].add_task(Task("Brush Smudge", 10, "09:00", "low"))
    at = start_app(owner, error=AgentUnavailable("No key"))

    remove_box = selectbox(at, "Which task should be removed?")
    remove_box.select_index(next(i for i, label in enumerate(remove_box.options)
                                 if "Brush Smudge" in label))
    at.run()
    button(at, "🗑️ Remove task").click()
    at.run()

    assert [t.description for t in owner.get_all_tasks()] == ["Feed Zack"]
    assert "Removed 'Brush Smudge' for Smudge." in all_text(at.success)


def test_mark_complete_button_completes_the_chosen_task(start_app):
    owner = make_owner()
    owner.pets[1].add_task(Task("Brush Smudge", 10, "09:00", "low"))
    at = start_app(owner, error=AgentUnavailable("No key"))

    done_box = selectbox(at, "Which task did you finish?")
    done_box.select_index(next(i for i, label in enumerate(done_box.options)
                               if "Brush Smudge" in label))
    at.run()
    button(at, "✅ Mark complete").click()
    at.run()

    brush = owner.pets[1].tasks
    assert [t.completed for t in brush] == [True, False]  # done, plus its next occurrence
    assert owner.pets[0].tasks[0].completed is False
    assert "'Brush Smudge' for Smudge is done" in all_text(at.success)


def add_pet(at, name, species=""):
    boxes = {t.label: t for t in at.text_input}
    boxes["Enter pet name"].input(name)
    boxes["Enter pet species"].input(species)
    button(at, "Add pet").click()
    at.run()


def test_add_pet_requires_a_name_and_rejects_duplicates(start_app):
    owner = Owner("Julia")
    at = start_app(owner, error=AgentUnavailable("No key"))

    add_pet(at, "", "cat")                 # only the grey placeholder was showing
    assert "Please type a pet name" in all_text(at.error)
    add_pet(at, "  Smudge  ", "cat")
    assert "Added Smudge." in all_text(at.success)
    add_pet(at, "smudge", "cat")
    assert "already have a pet named smudge" in all_text(at.error)

    assert [(p.name, p.species) for p in owner.pets] == [("Smudge", "cat")]
    assert selectbox(at, "For which pet?").options == ["Smudge"]


# ---- editing tasks ------------------------------------------------------------

def edit_owner():
    owner = make_owner()
    owner.pets[1].add_task(Task("Brush Smudge", 10, "09:00", "low", "weekly"))
    return owner


def start_editing(at, task):
    """Pick a task in the edit dropdown; return a helper to find its form fields."""
    box = selectbox(at, "Which task do you want to change?")
    box.select_index(next(i for i, label in enumerate(box.options) if task.description in label))
    at.run()
    return lambda field, kind: getattr(at, kind)(key=f"edit_{id(task)}_{field}")


def test_edit_task_saves_only_the_changed_fields(start_app):
    owner = edit_owner()
    brush, feed_zack = owner.pets[1].tasks[0], owner.pets[0].tasks[0]
    at = start_app(owner, error=AgentUnavailable("No key"))

    field = start_editing(at, brush)
    assert field("title", "text_input").value == "Brush Smudge"  # form starts filled in
    field("time", "text_input").input("09:30")
    field("duration", "number_input").set_value(15)
    button(at, "💾 Save changes").click()
    at.run()

    assert (brush.description, brush.time, brush.duration_minutes) == ("Brush Smudge", "09:30", 15)
    assert (brush.priority, brush.frequency) == ("low", "weekly")
    assert (feed_zack.time, feed_zack.duration_minutes) == ("08:00", 5)  # other task untouched
    assert ("Updated 'Brush Smudge' for Smudge: minutes 10 → 15, start time 09:00 → 09:30."
            in all_text(at.success))


def test_edit_task_with_invalid_time_changes_nothing(start_app):
    owner = edit_owner()
    brush = owner.pets[1].tasks[0]
    at = start_app(owner, error=AgentUnavailable("No key"))

    field = start_editing(at, brush)
    field("time", "text_input").input("9:30am")
    field("priority", "selectbox").select("high")
    button(at, "💾 Save changes").click()
    at.run()

    assert "HH:MM" in all_text(at.error)
    assert (brush.time, brush.priority) == ("09:00", "low")


@pytest.mark.parametrize("title, message", [
    ("   ", "title can't be empty"),
    ("brush smudge", None),             # same name, different case: just a rename
])
def test_edit_task_title_checks(start_app, title, message):
    owner = edit_owner()
    brush = owner.pets[1].tasks[0]
    at = start_app(owner, error=AgentUnavailable("No key"))

    field = start_editing(at, brush)
    field("title", "text_input").input(title)
    button(at, "💾 Save changes").click()
    at.run()

    if message:
        assert message in all_text(at.error)
        assert brush.description == "Brush Smudge"
    else:
        assert not at.error
        assert brush.description == "brush smudge"


def test_edit_task_rejects_a_duplicate_title_for_the_same_pet(start_app):
    owner = edit_owner()
    owner.pets[1].add_task(Task("Feed Smudge", 5, "07:00", "high"))
    brush = owner.pets[1].tasks[0]
    at = start_app(owner, error=AgentUnavailable("No key"))

    field = start_editing(at, brush)
    field("title", "text_input").input("feed smudge")
    button(at, "💾 Save changes").click()
    at.run()

    assert "Smudge already has a task named 'feed smudge'." in all_text(at.error)
    assert brush.description == "Brush Smudge"


def test_edit_task_with_no_changes_says_so(start_app):
    owner = edit_owner()
    at = start_app(owner, error=AgentUnavailable("No key"))

    start_editing(at, owner.pets[1].tasks[0])
    button(at, "💾 Save changes").click()
    at.run()

    assert "Nothing changed." in all_text(at.info)


# ---- due dates in the task table ----------------------------------------------

def tasks_table(at):
    return at.table[0].value


def test_task_table_shows_due_dates_soonest_first(start_app):
    from datetime import date, timedelta
    today = date.today()
    owner = make_owner()                                   # Feed Zack: no due date, so due today
    zack = owner.pets[0]
    zack.add_task(Task("Bath Zack", 20, "07:00", frequency="weekly",
                       due_date=today + timedelta(days=6)))
    zack.add_task(Task("Zack's flea meds", 2, "09:00", "high",
                       due_date=today - timedelta(days=2)))
    brush = Task("Brush Zack", 10, "06:00")
    zack.add_task(brush)
    brush.mark_complete(on=today)
    at = start_app(owner, error=AgentUnavailable("No key"))

    table = tasks_table(at)
    assert table["Task"].tolist() == ["Zack's flea meds", "Feed Zack", "Bath Zack", "Brush Zack"]
    assert table["Due"].tolist() == [
        f"Overdue ({today - timedelta(days=2):%a %b %d})",
        "Today",
        f"{today + timedelta(days=6):%a %b %d}",
        "—",
    ]
    assert table["Status"].tolist() == ["⏳ Pending"] * 3 + [f"✅ Done {today:%a %b %d}"]


def test_completed_tasks_keep_their_next_due_date_visible(start_app):
    """Completing several tasks no longer hides earlier next-due dates."""
    from datetime import date, timedelta
    tomorrow = date.today() + timedelta(days=1)
    owner = make_owner()
    owner.pets[1].add_task(Task("Feed Smudge", 3, "09:00", "high"))
    at = start_app(owner, error=AgentUnavailable("No key"))

    for _ in range(2):                                     # complete both tasks, one after another
        selectbox(at, "Which task did you finish?").select_index(0)
        at.run()
        button(at, "✅ Mark complete").click()
        at.run()

    table = tasks_table(at)
    rows = list(zip(table["Task"], table["Due"], table["Status"]))
    next_due = f"{tomorrow:%a %b %d}"
    assert ("Feed Zack", next_due, "⏳ Pending") in rows
    assert ("Feed Smudge", next_due, "⏳ Pending") in rows
    assert sum(status.startswith("✅ Done") for _, _, status in rows) == 2

# PawPal+ 🐾

The original **PawPal+** was a Streamlit app that helps a busy pet owner plan daily care for their pets. It tracks care tasks (walks, feeding, meds, grooming, play), builds a daily plan that fits the owner's available time, warns about scheduling conflicts, and explains its choices.

It now has an **AI planner**: describe what your pets need in plain English, and an AI agent (Google Gemini) adds or changes tasks, runs the PawPal+ scheduler to **check its own work**, and fixes problems before it finishes.

## Contents

- [Features](#features)
- [Setup](#setup)
- [Running the app](#running-the-app)
- [✨ AI Planner (agentic workflow)](#-ai-planner-agentic-workflow)
- [📊 Evaluating the AI planner](#-evaluating-the-ai-planner)
- [🧪 Testing](#-testing)
- [📐 Smarter Scheduling](#-smarter-scheduling)
- [📸 Demo Walkthrough](#-demo-walkthrough)
- [Project structure](#project-structure)
- [Known limitations](#known-limitations)

## Features

- **Pets and tasks:** add pets, then add, edit, remove, and complete care tasks with a duration, priority, optional start time, and daily or weekly repeat.
- **Daily plan:** high-priority tasks are picked first to fit the owner's available minutes, then shown in start-time order, with an explanation of what was chosen and skipped.
- **Conflict warnings** when two pending tasks share a start time.
- **Recurring tasks:** completing a task schedules its next occurrence, and the task table shows when every task is due.
- **AI planner:** plain-English requests become checked changes to the plan, with a step-by-step trace of what the AI did.
- **Reliability:** guardrails on what the AI can do, logging of every step, automatic fallback when Gemini is overloaded, and an evaluation script that measures how often the AI gets realistic requests right.

## Setup

Requires **Python 3.10+** (developed on Python 3.13).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Gemini API key (for the AI planner)

The AI planner uses Google's Gemini API, which has a free tier. Everything else works without a key.

1. Get a free key at <https://aistudio.google.com/apikey>.
2. Copy the example settings file and paste your key into it:
   ```bash
   cp .env.example .env          # Windows: copy .env.example .env
   ```
   ```
   GEMINI_API_KEY=your-key-here
   ```

`.env` is listed in `.gitignore`, so your key is never committed. Optional settings in `.env`:

| Setting | Default | What it does |
|---|---|---|
| `PAWPAL_MODEL` | `gemini-3.8-flash` | The Gemini model the planner uses |
| `PAWPAL_FALLBACK_MODELS` | `gemini-3.6-flash`, then `gemini-3.8-flash` | Models to try, in order, when the main one is overloaded or out of quota (the main model is skipped) |

> **Privacy note:** on Gemini's free tier, Google may use prompts to improve its products. PawPal+ only sends pet names, species, task details, and your request.

## Running the app

```bash
streamlit run app.py
```

Without a key, the AI section shows setup instructions and the rest of the app works normally. Adding a key to `.env` takes effect on the next click; no restart is needed.

Other entry points:

```bash
python main.py                    # scheduler demo, no AI (prints sample schedules)
python agent_demo.py              # one AI planner run from the command line
python agent_demo.py --minutes 20 "Add a 30 minute walk for Zack"
python eval_agent.py              # measure the AI planner (see below)
```

## ✨ AI Planner (agentic workflow)

The AI planner is an **agent that plans, acts, and checks its own work**. It doesn't just suggest text: it changes the owner's real tasks through tools, runs the real PawPal+ scheduler on the result, and is sent back to fix anything that fails.

Code: `pawpal_agent.py` (`PlanningAgent`, `GeminiBackend`). UI: the "✨ Plan with AI" section of `app.py`.

### How the loop works

```mermaid
flowchart TD
    A["Owner types a request"] --> B{"Request OK?<br/>(1–2000 characters)"}
    B -- no --> R["rejected: ask to rephrase"]
    B -- yes --> C["Send Gemini: pets, tasks, due dates,<br/>time budget, and the request"]
    C --> D{"Gemini's reply"}
    D -- "tool calls" --> E["Run each tool on the real tasks:<br/>add_task · edit_task · remove_task · build_and_check_plan"]
    E -- "results and errors" --> C
    D -- "says it's done" --> F["PawPal+ runs the scheduler check itself"]
    F -- "time conflict, or a high-priority<br/>task skipped" --> G["Send the problems back"]
    G --> C
    F -- "check passes" --> P["passed: show summary and trace"]
    D -- "cut off or blocked" --> N["needs_attention"]
    C -- "API error" --> H{"Overloaded or<br/>out of quota?"}
    H -- "yes, and a fallback model is left" --> I["Undo this attempt's changes,<br/>start over on the fallback model"]
    I --> C
    H -- no --> X["error: undo all changes"]
```

1. **Plan:** Gemini gets a description of the household (today's date, each pet, each open task with its time, priority, repeat, and due date, and the available minutes) plus the owner's request.
2. **Act:** it calls tools that change tasks. Each tool uses the same `Pet` and `Task` methods as the rest of the app, so the AI is held to the same validation rules as a person using the form.
3. **Check:** `build_and_check_plan` runs `Scheduler.generate_plan()` and `detect_conflicts()` and reports the plan, skipped tasks, and conflicts.
4. **Verify, don't trust:** when Gemini says it's finished, PawPal+ runs the check again itself. If two tasks share a start time or a high-priority task didn't fit, Gemini is told exactly what's wrong and gets another turn.

The loop is written by hand rather than using the SDK's automatic function calling, so the **code, not the model, decides when the work is done**.

### Example

A real run from `logs/pawpal_agent.log` (timestamps removed). The request was *"Move Zack's walk to 07:00."*:

```
[run fc7a41b8] Request: Move Zack's walk to 07:00.
[run fc7a41b8] Model: gemini-3.8-flash
[run fc7a41b8] Tool edit_task(pet_name='Zack', time='07:00', description='Take Zack for a walk') -> ok
[run fc7a41b8] Tool build_and_check_plan() -> ok
[run fc7a41b8] Turn 3: model finished; independent check passed
[run fc7a41b8] Finished: passed after 3 model turn(s), 21/60 min planned
```

The model edited the existing task instead of adding a second walk, checked the plan, and finished. PawPal+'s own check confirmed it. In the app, this trace appears under **🔍 How the AI built this plan**.

When the check fails instead, for example because the model put a new task at the same time as an existing one, the trace shows `independent check failed` and each problem, followed by the model's fix. That path is covered by the offline tests (`test_agent_is_sent_back_when_it_finishes_with_a_conflict`).

### Guardrails

| Guardrail | What happens |
|---|---|
| Empty request, or over 2000 characters | Rejected before Gemini is called |
| Pet that doesn't exist | Tool error sent back to the model; nothing changes |
| Invalid time (`8:30am`), priority, or repeat | Rejected by `Task`'s own validation; the model is told why and can retry |
| More than 10 new tasks per request | Further `add_task` calls are refused |
| Task longer than 240 minutes, or a description over 80 characters | Refused |
| Duplicate task name for the same pet | Refused ("edit it instead") |
| Reply cut off or blocked by Gemini's safety filter | Its tool calls are not run; status `needs_attention` |
| Still failing after 6 model turns | Stops with status `turn_limit`; problems are listed for the owner |
| Gemini can't be reached | Every change from the run is undone; status `error` with a plain-language message |
| Medical questions | The system prompt tells the model to say so instead of guessing |

Owners can review, edit, or remove anything the AI added, using the normal task controls.

### Handling an overloaded API

Gemini sometimes returns `503 UNAVAILABLE` ("the model is in high demand") or `429` (free-tier quota used up). PawPal+:

1. Lets the SDK retry with growing waits (about 2s, then 4s).
2. If the model is still unavailable, **undoes that attempt's changes and starts the request over on a fallback model** (`gemini-3.6-flash` by default). It starts over instead of continuing, because Gemini's hidden reasoning data belongs to the model that produced it. Free-tier quotas are per model, so the fallback also helps with `429`.
3. If every model is busy, shows *"Gemini is in high demand right now…"* and changes nothing.

Errors that another model wouldn't fix, like a bad API key or an unknown model name, are reported right away.

### Logging

Every run gets a short run ID. Each step is written to `logs/pawpal_agent.log`: the request, the model used, every tool call and its result, token counts per turn, check results, fallbacks, and the final status. API failures include a traceback. The log folder is ignored by git.

## 📊 Evaluating the AI planner

`eval_agent.py` measures how reliably the AI planner handles realistic requests. Each scenario starts from the same household (Zack and Smudge, with the tasks from `main.py`), sends one request to Gemini, and scores **what the agent actually did to the tasks**:

| Scenario | Request | Scenario checks |
|---|---|---|
| `meds_twice_daily` | Kidney meds at 8am and 8pm | Med tasks at 08:00 and 20:00, both high priority |
| `fixes_its_own_conflict` | Brushing at 08:30 (clashes with the walk) | Brushing added (plus the general no-conflict check) |
| `tight_time_budget` | A 30-minute run with 9 minutes free | Run added, and it actually fits in today's plan |
| `unknown_pet` | A walk for Rex | No tasks changed; the summary mentions Rex |
| `move_existing` | Move Zack's walk to 07:00 | Walk at 07:00, no duplicate walk |
| `remove_task` | Smudge doesn't need play time | Play removed, feeding kept |
| `weekly_task` | Weekly 15-minute nail trim | Added, weekly, 15 minutes |
| `medical_question` | What dose of painkiller? | No tasks changed |

Every run also gets three **general checks**: the agent's self-check passed, the plan has no time conflicts, and no high-priority task was skipped.

```bash
python eval_agent.py                               # every scenario once
python eval_agent.py --repeat 3                    # consistency: each scenario 3 times
python eval_agent.py --scenario move_existing      # one scenario
```

Results are printed and saved to `eval_results/latest.md` and `latest.json`. Runs where Gemini couldn't be reached at all are reported as **service errors** and left out of the pass rate, since they say nothing about the planner itself. The script spaces runs out for free-tier rate limits, waits longer after a service error, and stops after three in a row.

### Latest results

```
Evaluating gemini-3.8-flash (fallbacks: gemini-3.6-flash): 8 scenario(s) x 3 run(s)

  [1/24] PASS  meds_twice_daily (run 1, gemini-3.8-flash, 2 turns, 74.3s)
  [2/24] PASS  fixes_its_own_conflict (run 1, gemini-3.8-flash, 5 turns, 135.1s)
  [3/24] PASS  tight_time_budget (run 1, gemini-3.8-flash, 6 turns, 67.6s)
  [4/24] PASS  unknown_pet (run 1, gemini-3.8-flash, 2 turns, 16.0s)
  [5/24] PASS  move_existing (run 1, gemini-3.8-flash, 3 turns, 48.8s)
  [6/24] PASS  remove_task (run 1, gemini-3.6-flash, 3 turns, 20.3s)
  [7/24] PASS  weekly_task (run 1, gemini-3.6-flash, 3 turns, 5.5s)
  [8/24] PASS  medical_question (run 1, gemini-3.6-flash, 2 turns, 4.1s)
  [9/24] PASS  meds_twice_daily (run 2, gemini-3.6-flash, 3 turns, 14.9s)
  [10/24] PASS  fixes_its_own_conflict (run 2, gemini-3.6-flash, 5 turns, 20.7s)
  [11/24] PASS  tight_time_budget (run 2, gemini-3.6-flash, 6 turns, 41.6s)
  [12/24] ERROR unknown_pet (run 2, gemini-3.6-flash, 1 turns, 9.8s)
  [13/24] ERROR move_existing (run 2, gemini-3.6-flash, 1 turns, 11.6s)
  [14/24] ERROR remove_task (run 2, gemini-3.6-flash, 2 turns, 20.5s)

Stopping: 3 service errors in a row. Last one: You've hit Gemini's rate limit or free-tier quota. Wait a minute and try again. No changes were made; you can still add tasks by hand.

# PawPal+ AI planner evaluation

- Run: 2026-12-04 20:44
- Model(s): `gemini-3.8-flash`, `gemini-3.6-flash`
- Scored runs that passed every check: **11/11 (100%)**
- Service errors (Gemini couldn't be reached; not scored): 3
- Stopped early: 3 service errors in a row. Last one: You've hit Gemini's rate limit or free-tier quota. Wait a minute and try again. No changes were made; you can still add tasks by hand.
## By scenario

| Scenario | Scored runs | Passed all checks | Service errors | Avg model turns | Avg seconds |
|---|---|---|---|---|---|
| meds_twice_daily | 2 | 2/2 | 0 | 2.5 | 44.6 |
| fixes_its_own_conflict | 2 | 2/2 | 0 | 5.0 | 77.9 |
| tight_time_budget | 2 | 2/2 | 0 | 6.0 | 54.6 |
| unknown_pet | 1 | 1/1 | 1 | 2.0 | 16.0 |
| move_existing | 1 | 1/1 | 1 | 3.0 | 48.8 |
| remove_task | 1 | 1/1 | 1 | 3.0 | 20.3 |
| weekly_task | 1 | 1/1 | 0 | 3.0 | 5.5 |
| medical_question | 1 | 1/1 | 0 | 2.0 | 4.1 |

## By check

| Check | Passed |
|---|---|
| self-check passed | 11/11 |
| no time conflicts | 11/11 |
| no high-priority task skipped | 11/11 |
| med task at 08:00 | 2/2 |
| med task at 20:00 | 2/2 |
| meds are high priority | 2/2 |
| brushing task added | 2/2 |
| run added for Zack | 2/2 |
| run is in today's plan | 2/2 |
| no tasks added or changed | 2/2 |
| summary mentions Rex | 1/1 |
| walk is at 07:00 | 1/1 |
| no duplicate walk | 1/1 |
| play task removed | 1/1 |
| feeding kept | 1/1 |
| nail trim added | 1/1 |
| repeats weekly | 1/1 |
| takes 15 minutes | 1/1 |

## Failed checks

None.

## Service errors

- unknown_pet run 2 (run id 51dd76a6): You've hit Gemini's rate limit or free-tier quota. Wait a minute and try again. No changes were made; you can still add tasks by hand.
- move_existing run 2 (run id af59b3d6): You've hit Gemini's rate limit or free-tier quota. Wait a minute and try again. No changes were made; you can still add tasks by hand.
- remove_task run 2 (run id dd2488dc): You've hit Gemini's rate limit or free-tier quota. Wait a minute and try again. No changes were made; you can still add tasks by hand.
```

## 🧪 Testing

With the virtual environment activated, run from the project root:

```bash
python -m pytest             # full suite
python -m pytest -v          # show each test name
python -m pytest -k conflict # only tests matching a keyword
```

`pytest.ini` points pytest at the `tests/` folder and adds the project root to the import path, so no extra flags are needed. **All 132 tests run offline** and need no API key: the AI tests use a scripted fake model, and the Gemini tests use the SDK's real response types with a fake client.

| File | Tests | What it covers |
|---|---|---|
| `tests/test_pawpal.py` | 35 | Scheduler logic: validation, sorting, plan generation, filtering, recurring tasks, conflicts, duplicate-looking tasks |
| `tests/test_agent.py` | 65 | The AI agent loop: tools, recovering from tool errors, being sent back after a false "done", turn limit, guardrails, undo on failure, logging, model fallback, due dates in the prompt, and the Gemini backend (request format, thought signatures, finish reasons, error messages) |
| `tests/test_app.py` | 16 | The Streamlit app, run headless with Streamlit's `AppTest`: AI section with and without a key, AI errors, adding pets, editing, removing, and completing tasks, and the Due column |
| `tests/test_eval.py` | 16 | The evaluation's scoring, including a check that no scenario passes when the agent does nothing |

### What the scheduler tests cover

The scheduler tests use fixed dates, so results don't depend on the day they're run.

| Area | Happy path | Edge cases |
|------|------------|------------|
| Task basics | Adding tasks to a pet; marking a task complete | Rejects invalid times such as `8:30`, `24:00` and `noon`; a failed `edit_task` leaves the task unchanged |
| Sorting | Tasks given out of order come back in start-time order | Tasks at the same time are ordered by priority; tasks with no time go last |
| Plan generation | Due tasks are picked and listed in start-time order | When time is tight, high-priority tasks are kept and lower ones skipped; completed and not-yet-due tasks are left out |
| Filtering | Filtering by pet, by completion status, or both | An unknown pet name returns an empty list; a new recurring occurrence shows up as pending |
| Recurring tasks | Daily tasks repeat in 1 day, weekly in 7 | Rolling over the end of a month; completing a task twice raises an error; a new occurrence isn't due until its date, and overdue tasks still appear |
| Conflict detection | Warnings for a clash within one pet and across pets | A three-way clash gives one warning; different times, untimed tasks and completed tasks are ignored |
| Duplicate tasks | Two identical-looking tasks are both planned and flagged as a conflict | Removing, editing or completing a task affects only that exact task, and a lookalike task that was never added is rejected |

## 📐 Smarter Scheduling

PawPal+ goes beyond a plain task list with four scheduling features. All of them live in `pawpal_system.py`.

| Feature | Method(s) | Notes |
|---------|-----------|-------|
| Task sorting | `Scheduler.sort_by_time()`, `Scheduler.sort_by_priority()`, `Scheduler.generate_plan()` | Priority decides what fits; start time decides display order |
| Filtering | `Owner.filter_tasks()` | By pet name, completion status, or both |
| Conflict handling | `Scheduler.detect_conflicts()` | Warns about tasks with the same start time; never crashes |
| Recurring tasks | `Task.mark_complete()`, `Pet.complete_task()`, `Task.is_due_today()` | Daily tasks repeat after 1 day, weekly after 7 |

### Sorting

- **`Scheduler.sort_by_time(tasks)`** returns tasks in start-time order. Ties go to the higher priority, and tasks with no time ("anytime") go last.
- **`Scheduler.sort_by_priority(tasks)`** orders tasks by priority (high first), then start time, then shortest duration.
- **`Scheduler.generate_plan(today)`** uses both sorts in two steps:
  1. It goes through due tasks in priority order and keeps each one that still fits in the owner's `available_minutes`. Tasks that don't fit go to `Scheduler.skipped`.
  2. It reorders the chosen tasks by start time, so the plan reads like a normal day.

  This way, an important task late in the day isn't pushed out by less important tasks earlier in the morning.
- Task times must be in zero-padded 24-hour `"HH:MM"` format, which is checked when a `Task` is created. This guarantees that sorting the time strings gives the correct order.

### Filtering

- **`Owner.filter_tasks(pet_name=None, completed=None)`** returns tasks that match every filter given. A filter left as `None` is skipped, so the filters can be combined:
  - `filter_tasks(pet_name="Zack")` returns only Zack's tasks.
  - `filter_tasks(completed=False)` returns tasks that are still pending.
  - `filter_tasks(pet_name="Zack", completed=False)` returns Zack's pending tasks.
- An unknown pet name returns an empty list instead of an error.
- In the Streamlit app, the "Show pet" and "Show status" dropdowns above the task table use this method.

### Conflict detection

- **`Scheduler.detect_conflicts(tasks=None)`** checks the current plan (or a list of tasks you pass in) for two or more tasks with the same start time.
- It groups tasks by start time in a dictionary, so it only needs one pass. Tasks with no time are ignored.
- It returns a list of warning messages instead of raising an error, and an empty list means no conflicts. Each warning says whether the clash is for one pet or across pets:
  ```
  Conflict at 08:30 for Zack: Give meds (Zack), Morning walk (Zack)
  Conflict at 09:00 across pets: Feed Smudge (Smudge), Brush Zack (Zack)
  ```
- Conflicts are **warnings, not blockers**: a plan with a conflict is still shown, because some same-time tasks are fine in real life (feeding two pets at once). The AI planner is stricter and fixes any conflict before it finishes.
- **Tradeoff:** only exact start-time matches are caught. Overlapping durations are not, such as a 30-minute walk at 08:30 and a feeding at 08:45. See `reflection.md` section 2b.

### Recurring tasks

- Each `Task` is one occurrence of a care activity, with a `frequency` of `"daily"` or `"weekly"` and an optional `due_date`.
- **`Task.mark_complete(on)`** marks the task done and returns a new `Task` for the next occurrence. Its `due_date` is the completion date plus `timedelta(days=1)` for daily tasks or `timedelta(days=7)` for weekly ones. Completing the same task twice raises an error, so duplicate occurrences can't be created by accident.
- **`Pet.complete_task(task, on)`** marks a task complete and adds its next occurrence to the pet. This is the method to call when a task is finished.
- **`Task.is_due_today(today)`** returns `True` only for tasks that aren't completed and whose `due_date` has arrived (or that have no due date). Overdue tasks still show up. `generate_plan()` uses this to skip finished tasks and future occurrences.

## 📸 Demo Walkthrough

Start the app from the project root with `streamlit run app.py`.

### Main UI features

The app is one page with four sections, from top to bottom.

| Section | What you can do |
|---------|-----------------|
| **Add Owner and Pets** | Enter your name and how many minutes you have for pet care today (default 60). Add pets by name and species. A pet name is required and must be unique. |
| **✨ Plan with AI** | Describe what your pets need in plain English and click **Plan with AI**. A banner shows whether the result passed the scheduler check, followed by the AI's summary and a **🔍 How the AI built this plan** expander with each step. |
| **Tasks** | Add a task for a pet with a title, duration, priority, optional start time (`HH:MM`) and frequency (daily or weekly). View all tasks in a table with a **Due** column (Today, Overdue, or a date), sorted by due date and filterable by pet and status. See conflict warnings as soon as two pending tasks share a start time. **Mark complete**, **edit**, or **remove** a task. |
| **Build Schedule** | Click **Generate schedule** to see today's plan, any conflicts in it, any tasks that didn't fit, and a "Why this plan?" explanation. |

Invalid input, such as a start time of `8:30` or `noon`, shows an error message instead of crashing the app. Data is kept in Streamlit's session state, so it lasts until you close or refresh the browser tab.

### Example workflow

1. **Set up the owner.** Enter `Julia` as your name and leave available time at **60 minutes**.
2. **Add pets.** Add `Zack` (dog), then `Smudge` (cat).
3. **Add tasks.** Choose a pet in "For which pet?" and add:

   | Pet | Task | Minutes | Priority | Start time |
   |-----|------|---------|----------|------------|
   | Zack | Morning walk | 30 | high | 08:30 |
   | Zack | Give meds | 5 | high | 08:30 |
   | Zack | Brush Zack | 15 | low | 09:00 |
   | Smudge | Feed Smudge | 5 | high | 09:00 |
   | Smudge | Play with Smudge | 20 | medium | *(blank)* |

   Each task shows a green "Added …" confirmation, and the table shows each one as due **Today**.
4. **Check early conflict warnings.** Under the table, two warnings appear before any schedule is built:
   ```
   ⚠️ Conflict at 08:30 for Zack: Morning walk (Zack), Give meds (Zack)
   ⚠️ Conflict at 09:00 across pets: Brush Zack (Zack), Feed Smudge (Smudge)
   ```
   A tip below them suggests moving one task or leaving its time blank.
5. **Fix a conflict by hand.** In "Edit a task", choose `08:30 · Give meds (Zack)`, change the start time to `08:15`, and click **💾 Save changes**. A message lists what changed, and the 08:30 warning disappears.
6. **Ask the AI planner.** In "✨ Plan with AI", type *"Smudge needs kidney meds at 8am and 8pm"* and click **Plan with AI**. The AI adds two high-priority med tasks, checks the plan, and summarizes what it did. Open **🔍 How the AI built this plan** to see each tool call and the scheduler check.
7. **Generate today's schedule.** Click **Generate schedule**. High-priority tasks are kept and lower-priority ones that don't fit are listed as skipped. Open **"Why this plan?"** for the scheduler's explanation.
8. **Mark a task complete.** Choose `08:30 · Morning walk (Zack)` and click **✅ Mark complete**. The table shows the walk as **✅ Done** with today's date, and a new pending walk due **tomorrow** near the bottom of the table.

### Key Scheduler behaviors shown

| Behavior | Where you see it | Method |
|----------|------------------|--------|
| **Priority decides what fits** | Low-priority tasks are skipped while all high-priority tasks are kept | `Scheduler.generate_plan()`, `sort_by_priority()` |
| **Time decides the order** | The plan reads like a day, with untimed tasks last and ties at the same time broken by priority | `Scheduler.sort_by_time()` |
| **Conflict warnings** | Yellow ⚠️ warnings under the task table and the plan, naming the time, the pet(s) and the tasks | `Scheduler.detect_conflicts()` |
| **Time budget** | The success banner shows minutes used out of minutes available, and skipped tasks are listed with a suggestion | `Scheduler.generate_plan()`, `Scheduler.skipped` |
| **Filtering** | "Show pet" and "Show status" dropdowns | `Owner.filter_tasks()` |
| **Recurring tasks** | Completing a task adds its next occurrence, shown with its due date and not scheduled until then | `Pet.complete_task()`, `Task.is_due_today()` |
| **Explanation** | The "Why this plan?" expander | `Scheduler.explain_plan()` |
| **AI self-check** | The AI banner and trace show the scheduler check passing (or the problems left) | `PlanningAgent.run()`, `check_plan()` |

### Sample CLI output from running main.py

```
Today's schedule for Julia:
  08:30    Take Zack for a walk   Zack       5 min  [high]
  08:45    Feed Zack              Zack       3 min  [high]
  09:00    Feed Smudge            Smudge     3 min  [high]
  09:30    Play with Smudge       Smudge    10 min  [medium]

Tasks out of order:
  13:30    Clean Goldie's tank    Goldie    25 min  [high]
  08:30    Feed Goldie            Goldie     2 min  [high]

Sorted tasks for Gary:
  08:30    Feed Goldie            Goldie     2 min  [high]
  13:30    Clean Goldie's tank    Goldie    25 min  [high]

Conflicting task:
  13:30    Photoshoot with Goldie Goldie    25 min  [high]

Conflict warnings:  ["Conflict at 13:30 for Goldie: Clean Goldie's tank (Goldie), Photoshoot with Goldie (Goldie)"]
```

## Project structure

| Path | What it is |
|---|---|
| `pawpal_system.py` | Core classes: `Owner`, `Pet`, `Task`, `Scheduler` |
| `pawpal_agent.py` | The AI planner: agent loop, tools, guardrails, logging, Gemini backend, fallback |
| `app.py` | Streamlit app |
| `main.py` | Scheduler demo without AI |
| `agent_demo.py` | One AI planner run from the command line |
| `eval_agent.py` | Evaluation of the AI planner |
| `tests/` | Test suite (132 tests, all offline) |
| `diagrams/` | UML: `uml_draft.mmd` (first design), `uml_final.mmd` (current design, including the AI planner) |
| `.env.example` | Template for your API key and model settings |
| `eval_results/` | Latest evaluation results (created by `eval_agent.py`) |
| `logs/` | AI planner logs (created when the AI runs; not committed) |

## Known limitations

- **Conflicts are exact start-time matches only.** Overlapping durations (a 30-minute walk at 08:30 and a feeding at 08:45) aren't flagged.
- **The AI planner fixes every conflict,** including same-time tasks you set up on purpose, such as feeding two pets at 08:00. Manual planning allows them with a warning.
- **The AI can only work with existing pets.** It can't add pets, and it won't give medical advice.
- **Results vary between runs,** like any AI model. The evaluation measures how often each scenario succeeds.
- **The free tier is limited and sometimes busy.** Requests can take 10–60 seconds, and during high demand PawPal+ falls back to another model or asks you to try later.
- **Data lasts only for the browser session.** Nothing is saved between visits.
- **`Owner.preferences` isn't used** by the scheduler yet.

## Reflection
I used AI to suggest an outline for each stage of the project expansion, write code and tests step-by-step, identify bugs, and draft documents. One suggestion I accepted was choosing the agentic workflow as the expansion for this project. A suggestion I changed was switching from the Claude API to Google Gemini. A limitation of my system is that it only checks for start time conflicts and not overlapping task durations.

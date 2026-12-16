"""Load realistic sample tasks and calendar events into Daybook for testing.

Dates are relative to the moment you run it, so the data always contains
overdue, today, this-week and later items.

    python seed_data.py           add the sample data (safe to run twice)
    python seed_data.py --clear   remove only the sample data again

Your own tasks and connected calendars are never touched.
"""

import argparse
from contextlib import closing
from datetime import datetime, time, timedelta, timezone

from planner import (
    DEFAULT_DB_PATH,
    _connect,
    create_task,
    initialize_database,
    list_tasks,
    save_calendar_events,
    set_task_completed,
    update_task,
)


def _at(days, hour, minute=0):
    """Local date/time `days` from today at hour:minute."""
    day = datetime.now().date() + timedelta(days=days)
    return datetime.combine(day, time(hour, minute))


# (title, deadline or None, completed, estimated minutes)
SAMPLE_TASKS = [
    ("Submit data science assignment 3", lambda: _at(-1, 23, 59), False, 180),
    ("Pay phone bill", lambda: _at(-2, 12), False, 15),
    ("Email teacher about project feedback", lambda: _at(0, 17), False, 20),
    ("Buy groceries for the week", lambda: _at(0, 20), False, 45),
    ("Prepare the group meeting agenda", lambda: _at(1, 9, 30), False, 30),
    ("Fix the login bug in the team project", lambda: _at(1, 23, 59), False, 240),
    ("Do the laundry", lambda: _at(1, 22), False, 60),
    ("Finish AI final project report (10 pages)", lambda: _at(2, 23, 59), False, 480),
    ("Read chapter 5 of the networking textbook", lambda: _at(3, 18), False, 120),
    ("Prepare slides for the AI project demo", lambda: _at(4, 10), False, 180),
    ("Write a cover letter for the internship", lambda: _at(5, 17), False, 120),
    ("Study for the statistics exam", lambda: _at(6, 9), False, 600),
    ("Renew student bus pass", lambda: _at(9, 17), False, 30),
    ("Book a dentist appointment", None, False, 15),
    ("Review lecture notes from week 12", None, False, 60),
    ("Practice coding interview questions", None, False, 90),
    ("Register for the January exam session", lambda: _at(-3, 12), True, 15),
    ("Clean up the project's GitHub repository", None, True, 60),
]

# (title, day offset, start hour, duration in hours, location)
SAMPLE_EVENTS = [
    ("AI lecture", 0, 13, 2, "Campus room B2.14"),
    ("Project group meeting", 1, 10, 1, "Library study room"),
    ("Part-time job shift", 1, 17, 4, "City centre"),
    ("Data science lab", 2, 9, 3, "Campus room C1.02"),
    ("Doctor appointment", 2, 15, 1, "Health centre"),
    ("Team project stand-up", 3, 9.5, 0.5, "Online"),
    ("Gym", 3, 18, 1, "Sports centre"),
    ("Study group", 4, 10.5, 1.5, "Library"),
    ("Statistics Q&A session", 4, 14, 1.5, "Online"),
    ("Part-time job shift", 5, 10, 4, "City centre"),
    ("Dinner with family", 5, 19, 2, ""),
    ("Statistics exam", 6, 9, 3, "Exam hall A"),
]


def _sample_events():
    events = []
    for number, (title, days, hour, hours, location) in enumerate(SAMPLE_EVENTS, 1):
        start = _at(days, int(hour), int(hour % 1 * 60)).astimezone()
        end = start + timedelta(hours=hours)
        events.append(
            {
                "id": f"sample-{number}",
                "title": title,
                "start_at": start.astimezone(timezone.utc).isoformat(),
                "end_at": end.astimezone(timezone.utc).isoformat(),
                "location": location,
                "web_url": "",
            }
        )
    return events


def seed(db_path=DEFAULT_DB_PATH):
    initialize_database(db_path)
    existing = {task["title"]: task for task in list_tasks(db_path)}
    added = 0
    for title, deadline, completed, minutes in SAMPLE_TASKS:
        if title in existing:
            if existing[title]["estimated_minutes"] is None:
                update_task(existing[title]["id"], estimated_minutes=minutes, db_path=db_path)
            continue
        due_at = deadline().isoformat(timespec="minutes") if deadline else None
        task = create_task(title, due_at, db_path, estimated_minutes=minutes)
        if completed:
            set_task_completed(task["id"], True, db_path)
        added += 1
    events = _sample_events()
    save_calendar_events("demo", events, db_path)
    print(f"Added {added} sample tasks ({len(SAMPLE_TASKS) - added} were already there).")
    print(f"Loaded {len(events)} sample calendar events for the next 7 days.")


def clear(db_path=DEFAULT_DB_PATH):
    initialize_database(db_path)
    titles = [task[0] for task in SAMPLE_TASKS]
    with closing(_connect(db_path)) as connection:
        removed = connection.execute(
            f"DELETE FROM tasks WHERE title IN ({','.join('?' * len(titles))})",
            titles,
        ).rowcount
        connection.execute("DELETE FROM calendar_events WHERE provider = 'demo'")
        connection.commit()
    print(f"Removed {removed} sample tasks and all sample calendar events.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clear", action="store_true", help="remove the sample data")
    if parser.parse_args().clear:
        clear()
    else:
        seed()

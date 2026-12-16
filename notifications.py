"""Deadline reminders: 24 hours before, 2 hours before, and when overdue.

A background thread checks the saved tasks every minute. Each reminder is
recorded in the `notifications` table with the task's deadline at that moment,
so the same reminder is never sent twice, and changing a deadline starts its
reminders fresh.

Reminders are shown three ways, so the demo never depends on one of them:
- a Windows desktop notification (plyer),
- the console (always, and as the fallback if desktop notifications fail),
- inside Daybook (the page polls /api/notifications and shows new ones).
"""

import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timedelta

import planner
from planner import DEFAULT_DB_PATH

CHECK_INTERVAL = 60  # seconds
GROUP_AFTER = 3      # more reminders than this in one check → one combined pop-up

# (kind, how long before the deadline, notification heading). Most urgent first.
REMINDERS = [
    ("overdue", timedelta(0), "Overdue task"),
    ("2h", timedelta(hours=2), "Deadline in under 2 hours"),
    ("24h", timedelta(hours=24), "Deadline within 24 hours"),
]
HEADINGS = {kind: heading for kind, _, heading in REMINDERS}


def initialize(db_path=DEFAULT_DB_PATH):
    planner.initialize_database(db_path)
    with closing(planner._connect(db_path)) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id INTEGER NOT NULL,
                kind TEXT NOT NULL,
                due_at TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL,
                shown INTEGER NOT NULL DEFAULT 1,
                UNIQUE (task_id, kind, due_at)
            )
            """
        )
        connection.commit()


def _sent_kinds(connection, task):
    rows = connection.execute(
        "SELECT kind FROM notifications WHERE task_id = ? AND due_at = ?",
        (task["id"], task["due_at"]),
    ).fetchall()
    return {row["kind"] for row in rows}


def _message(task, now):
    # e.g. "“Report”: due today at 17:00 (in 1 hour)."
    return f"“{task['title']}”: {planner.describe_deadline(task['due_at'], now)}."


def collect_due_reminders(db_path=DEFAULT_DB_PATH, now=None):
    """Record and return the reminders that are due now and weren't sent yet.

    Only the most urgent reminder that applies is sent; the less urgent ones
    for the same deadline are recorded as skipped (shown = 0), so a task added
    1 hour before its deadline gets "due in 2 hours", not that plus "24 hours".
    """
    now = now or datetime.now()
    initialize(db_path)
    new = []
    with closing(planner._connect(db_path)) as connection:
        for task in planner.list_tasks(db_path):
            if task["completed"] or not task["due_at"]:
                continue
            due = planner._local_naive(task["due_at"])
            sent = _sent_kinds(connection, task)
            applicable = [r for r in REMINDERS if now >= due - r[1]]
            if not applicable:
                continue
            kind = applicable[0][0]  # the most urgent one
            records = []
            if kind not in sent:
                records.append((kind, _message(task, now), 1))
            for other_kind, _, _ in applicable[1:]:
                if other_kind not in sent:
                    records.append((other_kind, _message(task, now), 0))
            for record_kind, message, shown in records:
                try:
                    cursor = connection.execute(
                        "INSERT INTO notifications (task_id, kind, due_at, title, message, created_at, shown) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (task["id"], record_kind, task["due_at"], task["title"], message,
                         now.isoformat(timespec="seconds"), shown),
                    )
                except sqlite3.IntegrityError:
                    continue  # another check already recorded it
                if shown:
                    new.append({
                        "id": cursor.lastrowid, "task_id": task["id"], "kind": record_kind,
                        "heading": HEADINGS[record_kind],
                        "title": task["title"], "message": message,
                        "created_at": now.isoformat(timespec="seconds"),
                    })
        connection.commit()
    return new


def recent_notifications(db_path=DEFAULT_DB_PATH, after_id=0, limit=30):
    """Shown reminders, newest first (for the page)."""
    initialize(db_path)
    with closing(planner._connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT id, task_id, kind, title, message, created_at FROM notifications "
            "WHERE shown = 1 AND id > ? ORDER BY id DESC LIMIT ?",
            (int(after_id), int(limit)),
        ).fetchall()
    return [{**dict(row), "heading": HEADINGS.get(row["kind"], "Reminder")} for row in rows]


def show_desktop(title, message):
    """Show a desktop notification; always also print it. Never raises."""
    print(f"[Daybook reminder] {title}: {message}")
    try:
        from plyer import notification

        notification.notify(title=title, message=message[:250], app_name="Daybook", timeout=10)
        return True
    except Exception as error:  # plyer missing, no notification support, etc.
        print("  (desktop notification not available:", repr(error), ")")
        return False


def deliver(reminders):
    if not reminders:
        return
    if len(reminders) > GROUP_AFTER:
        overdue = sum(1 for r in reminders if r["kind"] == "overdue")
        soon = len(reminders) - overdue
        parts = []
        if overdue:
            parts.append(f"{overdue} overdue")
        if soon:
            parts.append(f"{soon} due soon")
        titles = ", ".join(r["title"] for r in reminders[:4])
        more = "…" if len(reminders) > 4 else ""
        show_desktop(f"Daybook: {' and '.join(parts)}", f"{titles}{more}")
        return
    for reminder in reminders:
        show_desktop(f"Daybook: {reminder['heading']}", reminder["message"])


def send_test():
    """For the demo: show a desktop notification right now."""
    ok = show_desktop(
        "Daybook: test notification",
        "Notifications work. You'll be reminded 24 hours and 2 hours before a "
        "deadline, and when a task becomes overdue.",
    )
    return {"desktop": ok}


def check_once(db_path=DEFAULT_DB_PATH, now=None):
    reminders = collect_due_reminders(db_path, now)
    deliver(reminders)
    return reminders


class ReminderThread(threading.Thread):
    """Checks deadlines every CHECK_INTERVAL seconds until stopped."""

    def __init__(self, db_path=DEFAULT_DB_PATH, interval=CHECK_INTERVAL):
        super().__init__(name="daybook-reminders", daemon=True)
        self.db_path = db_path
        self.interval = interval
        self.stopped = threading.Event()

    def run(self):
        while not self.stopped.is_set():
            try:
                check_once(self.db_path)
            except Exception as error:  # a reminder problem must never stop the app
                print("Reminder check failed:", repr(error))
            self.stopped.wait(self.interval)

    def stop(self):
        self.stopped.set()

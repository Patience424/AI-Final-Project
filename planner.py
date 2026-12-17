import json
import os
import re
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


# The one place to choose the model (or set the OLLAMA_MODEL environment variable).
DEFAULT_MODEL = "qwen2.5:3b"  # chosen with compare_models.py, see model_comparison.md
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL)
# Context window for every Ollama call. The default (4096) is too small: the
# tool schemas and rules alone are ~2,000 tokens, and when a conversation grew
# past the limit Ollama silently cut off the start of the prompt (the tools),
# so the model stopped calling them. Use the same value everywhere: a different
# size makes Ollama reload the model.
NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
DEFAULT_DB_PATH = Path(__file__).with_name("data") / "tasks.sqlite3"


class OllamaError(RuntimeError):
    pass


def _connect(db_path=DEFAULT_DB_PATH):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


# Columns for effort/priority estimates. *_source says who set a value:
# "user" (never overwritten by the AI), "ai", "guess" (AI unavailable:
# keyword guess) or "sample" (sample data).
NEW_TASK_COLUMNS = [
    ("description", "TEXT"),
    ("importance", "INTEGER"),          # 1 (optional) .. 5 (critical)
    ("estimate_source", "TEXT"),
    ("importance_source", "TEXT"),
    ("priority_override", "TEXT"),      # "high" / "medium" / "low" set by the user
    ("ai_reason", "TEXT"),              # the AI's one-sentence explanation
    ("estimate_status", "TEXT"),        # "pending" while the AI is estimating
]
TASK_COLUMNS = (
    "id, title, due_at, completed, estimated_minutes, planned_at, "
    + ", ".join(name for name, _ in NEW_TASK_COLUMNS)
)
PRIORITY_LEVELS = ("high", "medium", "low")


_init_lock = threading.Lock()


def initialize_database(db_path=DEFAULT_DB_PATH):
    # Background threads (reminders, estimates) start together; the lock stops
    # two of them adding the same new column at once.
    with _init_lock, closing(_connect(db_path)) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                due_at TEXT,
                completed INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS calendar_events (
                provider TEXT NOT NULL,
                event_id TEXT NOT NULL,
                title TEXT NOT NULL,
                start_at TEXT NOT NULL,
                end_at TEXT,
                location TEXT,
                web_url TEXT,
                PRIMARY KEY (provider, event_id)
            )
            """
        )
        # Upgrade older databases: add newer columns if missing.
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(tasks)")}
        if "estimated_minutes" not in columns:
            connection.execute("ALTER TABLE tasks ADD COLUMN estimated_minutes INTEGER")
        if "planned_at" not in columns:
            # When the user pinned the task in the week plan (local time).
            connection.execute("ALTER TABLE tasks ADD COLUMN planned_at TEXT")
        for name, kind in NEW_TASK_COLUMNS:
            if name not in columns:
                try:
                    connection.execute(f"ALTER TABLE tasks ADD COLUMN {name} {kind}")
                except sqlite3.OperationalError as error:
                    # Another process (e.g. seed_data.py) added it first.
                    if "duplicate column" not in str(error):
                        raise
        connection.commit()


def _local_iso(value, label):
    """Validate a local date/time string and return it as 'YYYY-MM-DDTHH:MM'."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Enter a valid {label}.")
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError as error:
        raise ValueError(f"Enter a valid {label}.") from error
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone().replace(tzinfo=None)
    return parsed.isoformat(timespec="minutes")


def validate_estimate(minutes):
    """An estimated duration in minutes (5 min to 24 h), or None for 'unknown'."""
    if minutes is None or minutes == "":
        return None
    if isinstance(minutes, bool):
        raise ValueError("Enter the estimated time in minutes.")
    try:
        minutes = int(minutes)
    except (TypeError, ValueError):
        raise ValueError("Enter the estimated time in minutes.") from None
    if not 5 <= minutes <= 24 * 60:
        raise ValueError("Estimated time must be between 5 minutes and 24 hours.")
    return minutes


def create_task(title, due_at=None, db_path=DEFAULT_DB_PATH, estimated_minutes=None,
                description=None, estimate_source="user"):
    if not isinstance(title, str):
        raise ValueError("A task title is required.")
    title = title.strip()
    if not title:
        raise ValueError("A task title is required.")
    if len(title) > 200:
        raise ValueError("Task titles must be 200 characters or fewer.")
    if due_at is not None and not isinstance(due_at, str):
        raise ValueError("Enter a valid deadline.")
    if due_at:
        try:
            due_at = datetime.fromisoformat(due_at).isoformat(timespec="minutes")
        except (TypeError, ValueError) as error:
            raise ValueError("Enter a valid deadline.") from error
    else:
        due_at = None
    estimated_minutes = validate_estimate(estimated_minutes)
    if description is not None:
        if not isinstance(description, str) or len(description) > 2000:
            raise ValueError("Descriptions must be text of 2,000 characters or fewer.")
        description = description.strip() or None

    initialize_database(db_path)
    with closing(_connect(db_path)) as connection:
        cursor = connection.execute(
            "INSERT INTO tasks (title, due_at, created_at, estimated_minutes, estimate_source, description) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (title, due_at, datetime.now().isoformat(timespec="seconds"), estimated_minutes,
             estimate_source if estimated_minutes is not None else None, description),
        )
        connection.commit()
        return get_task(cursor.lastrowid, db_path)


def get_task(task_id, db_path=DEFAULT_DB_PATH):
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            "SELECT " + TASK_COLUMNS + " FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()
    return _task_dict(row) if row else None


def _task_dict(row):
    return {
        "id": row["id"],
        "title": row["title"],
        "due_at": row["due_at"],
        "completed": bool(row["completed"]),
        "estimated_minutes": row["estimated_minutes"],
        "planned_at": row["planned_at"],
        **{name: row[name] for name, _ in NEW_TASK_COLUMNS},
    }


def validate_importance(value):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("Importance must be a number from 1 to 5.")
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise ValueError("Importance must be a number from 1 to 5.") from None
    if not 1 <= value <= 5:
        raise ValueError("Importance must be a number from 1 to 5.")
    return value


def set_task_fields(task_id, fields, db_path=DEFAULT_DB_PATH):
    """Low-level update of the estimate/priority columns (already validated)."""
    allowed = {name for name, _ in NEW_TASK_COLUMNS} | {"estimated_minutes"}
    unknown = set(fields) - allowed
    if unknown:
        raise ValueError(f"Unknown task fields: {', '.join(sorted(unknown))}")
    if not fields:
        return get_task(task_id, db_path)
    assignments = ", ".join(f"{name} = ?" for name in fields)
    with closing(_connect(db_path)) as connection:
        connection.execute(
            f"UPDATE tasks SET {assignments} WHERE id = ?", (*fields.values(), task_id)
        )
        connection.commit()
    return get_task(task_id, db_path)


def set_task_details(task_id, description=None, importance=None, priority_override=None,
                     db_path=DEFAULT_DB_PATH):
    """Changes the user makes: description, importance (1-5) and a priority
    override ("high"/"medium"/"low", or "" for automatic). None = unchanged."""
    if get_task(task_id, db_path) is None:
        return None
    fields = {}
    if description is not None:
        if not isinstance(description, str) or len(description) > 2000:
            raise ValueError("Descriptions must be text of 2,000 characters or fewer.")
        fields["description"] = description.strip() or None
    if importance is not None:
        fields["importance"] = validate_importance(importance)
        fields["importance_source"] = "user" if fields["importance"] else None
    if priority_override is not None:
        level = str(priority_override).strip().lower()
        if level not in PRIORITY_LEVELS + ("", "auto"):
            raise ValueError("Priority must be high, medium, low or automatic.")
        fields["priority_override"] = level if level in PRIORITY_LEVELS else None
    return set_task_fields(task_id, fields, db_path)


def update_task(
    task_id,
    title=None,
    due_at=None,
    clear_deadline=False,
    db_path=DEFAULT_DB_PATH,
    estimated_minutes=None,
    planned_at=None,
    clear_plan=False,
):
    """Change a task's title, deadline, estimated time and/or pinned time.
    Returns the task, or None if it doesn't exist."""
    task = get_task(task_id, db_path)
    if task is None:
        return None
    if clear_plan:
        task["planned_at"] = None
    elif planned_at is not None:
        task["planned_at"] = _local_iso(planned_at, "planned time")
    user_estimate = estimated_minutes is not None
    if user_estimate:
        task["estimated_minutes"] = validate_estimate(estimated_minutes)
    if title is not None:
        if not isinstance(title, str) or not title.strip():
            raise ValueError("A task title can't be empty.")
        if len(title.strip()) > 200:
            raise ValueError("Task titles must be 200 characters or fewer.")
        task["title"] = title.strip()
    if clear_deadline:
        task["due_at"] = None
    elif due_at:
        try:
            task["due_at"] = datetime.fromisoformat(due_at).isoformat(timespec="minutes")
        except (TypeError, ValueError) as error:
            raise ValueError("Enter a valid deadline.") from error
    with closing(_connect(db_path)) as connection:
        connection.execute(
            "UPDATE tasks SET title = ?, due_at = ?, estimated_minutes = ?, planned_at = ? WHERE id = ?",
            (task["title"], task["due_at"], task["estimated_minutes"], task["planned_at"], task_id),
        )
        if user_estimate:
            connection.execute("UPDATE tasks SET estimate_source = 'user' WHERE id = ?", (task_id,))
        connection.commit()
    return get_task(task_id, db_path)


# ---------------------------------------------------------------------------
# The user's own events (provider "local"). Sample events ("demo") can be
# edited the same way; synced calendars (Canvas, Outlook, feeds) are read-only.
# ---------------------------------------------------------------------------

EDITABLE_EVENT_PROVIDERS = ("local", "demo")


def _event_times(start_at, end_at):
    start = _local_iso(start_at, "start time")
    end = _local_iso(end_at, "end time")
    if end <= start:
        raise ValueError("The end time must be after the start time.")
    if datetime.fromisoformat(end) - datetime.fromisoformat(start) > timedelta(days=1):
        raise ValueError("Events can be at most 24 hours long.")
    to_utc = lambda value: datetime.fromisoformat(value).astimezone().astimezone(timezone.utc).isoformat()
    return to_utc(start), to_utc(end)


def _event_title(title):
    if not isinstance(title, str) or not title.strip():
        raise ValueError("An event title is required.")
    if len(title.strip()) > 200:
        raise ValueError("Event titles must be 200 characters or fewer.")
    return title.strip()


def add_local_event(title, start_at, end_at, db_path=DEFAULT_DB_PATH):
    import uuid

    title = _event_title(title)
    start, end = _event_times(start_at, end_at)
    initialize_database(db_path)
    event_id = "local-" + uuid.uuid4().hex[:12]
    with closing(_connect(db_path)) as connection:
        connection.execute(
            "INSERT INTO calendar_events (provider, event_id, title, start_at, end_at, location, web_url) "
            "VALUES ('local', ?, ?, ?, ?, '', '')",
            (event_id, title, start, end),
        )
        connection.commit()
    return event_id


def _editable_event(connection, event_id):
    placeholders = ",".join("?" * len(EDITABLE_EVENT_PROVIDERS))
    return connection.execute(
        f"SELECT provider, title, start_at, end_at FROM calendar_events "
        f"WHERE event_id = ? AND provider IN ({placeholders})",
        (event_id, *EDITABLE_EVENT_PROVIDERS),
    ).fetchone()


def update_local_event(event_id, title=None, start_at=None, end_at=None, db_path=DEFAULT_DB_PATH):
    """Change one of the user's own (or sample) events. Returns False if it
    doesn't exist or comes from a synced, read-only calendar."""
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection:
        row = _editable_event(connection, event_id)
        if row is None:
            return False
        new_title = _event_title(title) if title is not None else row["title"]
        if start_at is None or end_at is None:
            raise ValueError("Send both the start and end time.")
        start, end = _event_times(start_at, end_at)
        connection.execute(
            "UPDATE calendar_events SET title = ?, start_at = ?, end_at = ? "
            "WHERE event_id = ? AND provider = ?",
            (new_title, start, end, event_id, row["provider"]),
        )
        connection.commit()
    return True


def delete_local_event(event_id, db_path=DEFAULT_DB_PATH):
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection:
        row = _editable_event(connection, event_id)
        if row is None:
            return False
        connection.execute(
            "DELETE FROM calendar_events WHERE event_id = ? AND provider = ?",
            (event_id, row["provider"]),
        )
        connection.commit()
    return True


_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_TIME_PATTERN = re.compile(
    r"(?:\bat\s+)?\b(\d{1,2})(?:[:.h](\d{2}))?\s*(am|pm)?\b", re.IGNORECASE
)


def parse_deadline(text, now=None):
    """Turn a deadline written by the model or user into 'YYYY-MM-DDTHH:MM'.

    Accepts ISO dates ('2026-12-18', '2026-12-18 14:00', '2026-12-18T14:00') and
    simple phrases: 'today', 'tonight', 'tomorrow', a weekday ('friday',
    'next monday') or 'in 3 days', each optionally with a time ('6pm',
    '18:00', 'at 9:30 am'). A date without a time means the end of that day.
    Raises ValueError with a friendly message when it can't be read.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The deadline is empty.")
    now = now or datetime.now()
    raw = text.strip()
    try:
        parsed = datetime.fromisoformat(raw.replace(" ", "T", 1) if len(raw) > 10 else raw)
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone().replace(tzinfo=None)
        if len(raw) <= 10:  # date only
            parsed = datetime.combine(parsed.date(), time(23, 59))
        return parsed.isoformat(timespec="minutes")
    except ValueError:
        pass

    lowered = raw.lower()
    day = None
    if "tomorrow" in lowered:
        day = now.date() + timedelta(days=1)
    elif "today" in lowered or "tonight" in lowered:
        day = now.date()
    else:
        match = re.search(r"\bin\s+(\d{1,3})\s+days?\b", lowered)
        if match:
            day = now.date() + timedelta(days=int(match.group(1)))
        else:
            for index, name in enumerate(_WEEKDAYS):
                if re.search(rf"\b{name}\b", lowered):
                    ahead = (index - now.weekday()) % 7
                    if ahead == 0 or "next" in lowered:
                        ahead = ahead or 7
                    day = now.date() + timedelta(days=ahead)
                    break
    if day is None:
        raise ValueError(
            f"Couldn't understand the deadline '{raw}'. Use a date like "
            "'2026-12-18 14:00', or 'today', 'tomorrow', a weekday, or 'in 3 days', "
            "optionally with a time such as '6pm'."
        )

    clock = time(23, 59)
    remainder = re.sub(r"\bin\s+\d{1,3}\s+days?\b", " ", lowered)
    match = _TIME_PATTERN.search(remainder)
    if match:
        hour, minute, meridiem = int(match.group(1)), int(match.group(2) or 0), match.group(3)
        if meridiem:
            if not 1 <= hour <= 12:
                raise ValueError(f"'{match.group(0).strip()}' is not a valid time.")
            hour = hour % 12 + (12 if meridiem.lower() == "pm" else 0)
        if hour > 23 or minute > 59:
            raise ValueError(f"'{match.group(0).strip()}' is not a valid time.")
        clock = time(hour, minute)
    elif "tonight" in lowered:
        clock = time(21, 0)
    return datetime.combine(day, clock).isoformat(timespec="minutes")


def get_saved_tasks(scope="all", db_path=DEFAULT_DB_PATH, now=None, days=7):
    """Task lookup tool used to provide live, saved tasks to the assistant."""
    initialize_database(db_path)
    current = now or datetime.now()
    today = datetime.combine(current.date(), time.min)
    tomorrow = today + timedelta(days=1)
    next_week = today + timedelta(days=days)

    conditions = ["completed = 0"]
    parameters = []
    if scope == "today":
        conditions.append("(due_at IS NULL OR due_at < ?)")
        parameters.append(tomorrow.isoformat())
    elif scope == "upcoming":
        conditions.append("due_at >= ? AND due_at < ?")
        parameters.extend((today.isoformat(), next_week.isoformat()))
    elif scope == "overdue":
        conditions.append("due_at IS NOT NULL AND due_at < ?")
        parameters.append(current.isoformat())
    elif scope != "all":
        raise ValueError("Unknown task lookup scope.")

    query = (
        "SELECT " + TASK_COLUMNS + " FROM tasks WHERE "
        + " AND ".join(conditions)
        + " ORDER BY due_at IS NULL, due_at, id"
    )
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(query, parameters).fetchall()
    return [_task_dict(row) for row in rows]


def list_tasks(db_path=DEFAULT_DB_PATH):
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT " + TASK_COLUMNS + " FROM tasks "
            "ORDER BY completed, due_at IS NULL, due_at, id"
        ).fetchall()
    return [_task_dict(row) for row in rows]


def set_task_completed(task_id, completed, db_path=DEFAULT_DB_PATH):
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection:
        cursor = connection.execute(
            "UPDATE tasks SET completed = ? WHERE id = ?",
            (int(completed), task_id),
        )
        connection.commit()
    return get_task(task_id, db_path) if cursor.rowcount else None


def delete_task(task_id, db_path=DEFAULT_DB_PATH):
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection:
        cursor = connection.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        connection.commit()
    return cursor.rowcount > 0


def save_calendar_events(provider, events, db_path=DEFAULT_DB_PATH):
    if provider not in ("outlook", "canvas", "ics", "demo"):
        raise ValueError("Unknown calendar provider.")
    initialize_database(db_path)
    with closing(_connect(db_path)) as connection:
        connection.execute("DELETE FROM calendar_events WHERE provider = ?", (provider,))
        connection.executemany(
            """
            INSERT INTO calendar_events
                (provider, event_id, title, start_at, end_at, location, web_url)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    provider,
                    str(event["id"]),
                    event["title"][:300],
                    event["start_at"],
                    event.get("end_at"),
                    (event.get("location") or "")[:300],
                    event.get("web_url"),
                )
                for event in events
            ],
        )
        connection.commit()


def get_calendar_events(scope="upcoming", db_path=DEFAULT_DB_PATH, now=None):
    initialize_database(db_path)
    current = (now or datetime.now().astimezone()).astimezone()
    today = current.replace(hour=0, minute=0, second=0, microsecond=0)
    if scope == "today":
        start, end = today, today + timedelta(days=1)
    elif scope in ("upcoming", "all"):
        start, end = today, today + timedelta(days=7)
    elif scope == "overdue":
        return []
    else:
        raise ValueError("Unknown calendar lookup scope.")

    start_text = start.astimezone(timezone.utc).isoformat()
    end_text = end.astimezone(timezone.utc).isoformat()
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(
            """
            SELECT provider, event_id, title, start_at, end_at, location, web_url
            FROM calendar_events
            WHERE start_at >= ? AND start_at < ?
            ORDER BY start_at, provider
            """,
            (start_text, end_text),
        ).fetchall()
    return [
        {
            "provider": row["provider"],
            "id": row["event_id"],
            "title": row["title"],
            "start_at": row["start_at"],
            "end_at": row["end_at"],
            "location": row["location"],
            "web_url": row["web_url"],
        }
        for row in rows
    ]


def _scope_for_question(question):
    question = question.lower()
    # Whole words only: "later" or "latest" must not mean "overdue".
    if re.search(r"\b(overdue|late)\b", question):
        return "overdue"
    if "today" in question or "tomorrow" in question or "due today" in question:
        return "today"
    upcoming_phrases = ("upcoming", "coming up", "soon", "next week", "this week")
    if any(phrase in question for phrase in upcoming_phrases):
        return "upcoming"
    return "all"


def _post_ollama(payload):
    request = Request(
        OLLAMA_URL.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise OllamaError("Ollama returned an error: " + detail[:400]) from error
    except (URLError, TimeoutError) as error:
        raise OllamaError(
            "Can't reach Ollama. Start Ollama and make sure the selected model "
            f"({MODEL}) is installed."
        ) from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise OllamaError("Ollama returned an invalid response.") from error

    message = result.get("message", {})
    content = message.get("content", "").strip()
    if not content:
        raise OllamaError("Ollama returned an empty answer.")
    return content


def _empty_task_answer(scope):
    answers = {
        "today": "There are no tasks or calendar events scheduled for today.",
        "upcoming": "There are no tasks or calendar events in the next seven days.",
        "overdue": "You have no overdue tasks.",
        "all": "You don't have any open tasks saved yet. Add one and I'll help you choose where to start.",
    }
    return answers[scope]


def check_ollama():
    request = Request(OLLAMA_URL.rstrip("/") + "/api/tags")
    try:
        with urlopen(request, timeout=3) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, UnicodeDecodeError, json.JSONDecodeError):
        return {"available": False, "model": MODEL}
    installed = [model.get("name") for model in data.get("models", [])]
    return {"available": MODEL in installed, "model": MODEL}


def _local_naive(value):
    """Parse an ISO date/time and return it as naive local time."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone().replace(tzinfo=None)
    return parsed


def _plural(count, word):
    return f"{count} {word}{'' if count == 1 else 's'}"


def _day_phrase(day, today):
    """'today', 'tomorrow', 'yesterday' or e.g. 'Tue 15 Dec'."""
    offset = (day - today).days
    if offset == 0:
        return "today"
    if offset == 1:
        return "tomorrow"
    if offset == -1:
        return "yesterday"
    return f"{day:%a} {day.day} {day:%b}"


def describe_deadline(due_at, now):
    """Turn a stored deadline into plain words relative to `now`, so the model
    never has to do date arithmetic itself (small local models get it wrong)."""
    if not due_at:
        return "no deadline"
    due = _local_naive(due_at)
    when = f"{_day_phrase(due.date(), now.date())} at {due:%H:%M}"
    if due < now:
        days_late = (now.date() - due.date()).days
        if days_late == 0:
            hours_late = int((now - due).total_seconds() // 3600)
            late = _plural(hours_late, "hour") if hours_late else "less than an hour"
        else:
            late = _plural(days_late, "day")
        return f"OVERDUE by {late} (was due {when})"
    days_left = (due.date() - now.date()).days
    if days_left == 0:
        hours_left = int((due - now).total_seconds() // 3600)
        left = f"in {_plural(hours_left, 'hour')}" if hours_left else "in less than an hour"
        return f"due today at {due:%H:%M} ({left})"
    if days_left == 1:
        return f"due tomorrow at {due:%H:%M}"
    return f"due in {days_left} days ({when})"


def describe_event(event, now):
    """Describe a calendar event's time in plain words relative to `now`."""
    start = _local_naive(event["start_at"])
    end = _local_naive(event["end_at"]) if event.get("end_at") else None
    text = f"{_day_phrase(start.date(), now.date())} {start:%H:%M}"
    if end:
        text += f"–{end:%H:%M}"
    if end and start <= now < end:
        text += " (happening now)"
    elif (end or start) <= now:
        text += " (already over)"
    return text


def build_planning_context(tasks, events, now):
    """Plain-text task and calendar lines with pre-computed date labels."""
    task_lines = [
        f"- {task['title']}: {describe_deadline(task['due_at'], now)}"
        for task in tasks
    ] or ["- (no open tasks match this question)"]
    event_lines = []
    for event in events:
        line = f"- {describe_event(event, now)}: {event['title']}"
        if event.get("location"):
            line += f" ({event['location']})"
        event_lines.append(line)
    if not event_lines:
        event_lines = ["- (no calendar events in this period)"]
    return (
        "OPEN TASKS (most urgent first):\n"
        + "\n".join(task_lines)
        + "\n\nCALENDAR (fixed commitments, not tasks):\n"
        + "\n".join(event_lines)
    )


def answer_question(question, db_path=DEFAULT_DB_PATH, now=None, model=None):
    scope = _scope_for_question(question)
    tasks = get_saved_tasks(scope, db_path)
    events = get_calendar_events(scope, db_path)
    if not tasks and not events:
        return _empty_task_answer(scope)

    now = now or datetime.now()
    context = build_planning_context(tasks, events, now)
    system_prompt = (
        "You are a concise, supportive daily-planning assistant. "
        f"It is now {now:%A} {now.day} {now:%B %Y}, {now:%H:%M}.\n\n"
        f"The user's saved tasks (lookup scope '{scope}') and connected "
        "calendars contain exactly this:\n\n"
        f"{context}\n\n"
        "Rules:\n"
        "- Use only the tasks and events listed above. Never invent tasks, "
        "events or deadlines.\n"
        "- The deadline wording above is already correct. Copy it as written "
        "(e.g. 'OVERDUE by 1 day', 'due tomorrow at 10:00'). Do not work out "
        "dates or weekdays yourself.\n"
        "- OVERDUE tasks are the most urgent; mention them first.\n"
        "- Calendar items are commitments, not tasks to complete.\n"
        "- Give a short, clear overview in a few sentences and, when it fits "
        "the question, recommend one task to start with and why."
    )
    return _post_ollama(
        {
            "model": model or MODEL,
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": NUM_CTX},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question.strip()},
            ],
        }
    )

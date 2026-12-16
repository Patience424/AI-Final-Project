"""Daybook's long-term memory: the user's planning profile and remembered facts.

* The **profile** holds preferences the week planner uses: working hours,
  which days are work days, how long one focus (study) block is, and the
  break between blocks.
* **Facts** are short things the user asked Daybook to remember ("I'm a
  morning person", "Statistics is my hardest course"). They are added to the
  assistant's system prompt every turn, so the model "remembers" them across
  sessions without retraining.

Everything is stored locally in the same SQLite database as the tasks.
"""

import json
import re
from contextlib import closing
from datetime import datetime, time

import planner
from planner import DEFAULT_DB_PATH

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

DEFAULT_PROFILE = {
    "day_start": "09:00",          # earliest time Daybook plans tasks
    "day_end": "21:00",            # latest time a planned task may end
    "work_days": [0, 1, 2, 3, 4, 5, 6],  # 0 = Monday; days Daybook may plan tasks on
    "focus_minutes": 90,           # longest block for one task before a break
    "break_minutes": 15,           # break after each planned block
}
MAX_FACTS = 30
MAX_FACT_LENGTH = 200


def _initialize(connection):
    connection.execute(
        "CREATE TABLE IF NOT EXISTS profile (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            source TEXT NOT NULL,      -- "user" (settings) or "chat" (assistant)
            created_at TEXT NOT NULL
        )
        """
    )


# --------------------------------------------------------------------------
# Profile
# --------------------------------------------------------------------------

def parse_clock(value, label="Time"):
    """'9', '9:30', '09:30', '9am', '6.30pm', '18h' -> 'HH:MM'."""
    if isinstance(value, time):
        return value.strftime("%H:%M")
    text = str(value or "").strip().lower().replace(" ", "")
    match = re.fullmatch(r"(\d{1,2})(?:[:.h](\d{2}))?h?(am|pm)?", text)
    if not match:
        raise ValueError(f"{label} must be a time like 09:00 or 6pm.")
    hour, minute, suffix = int(match.group(1)), int(match.group(2) or 0), match.group(3)
    if suffix:
        if not 1 <= hour <= 12:
            raise ValueError(f"{label} must be a time like 09:00 or 6pm.")
        hour = hour % 12 + (12 if suffix == "pm" else 0)
    if hour == 24 and minute == 0:
        hour, minute = 23, 59  # "until midnight"
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"{label} must be a time like 09:00 or 6pm.")
    return f"{hour:02d}:{minute:02d}"


def _parse_days(value):
    """[0, 1, 2], ["monday", "tue"], "weekdays", "mon-fri", "weekends" -> sorted ints."""
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("weekdays", "mon-fri", "monday-friday", "monday to friday"):
            return [0, 1, 2, 3, 4]
        if text in ("weekends", "weekend", "sat-sun"):
            return [5, 6]
        if text in ("every day", "everyday", "all", "daily", "all days"):
            return list(range(7))
        value = re.split(r"[,\s]+", text)
    if not isinstance(value, (list, tuple)):
        raise ValueError("Work days must be a list of days.")
    days = set()
    for item in value:
        if isinstance(item, bool):
            raise ValueError("Work days must be a list of days.")
        if isinstance(item, int) and 0 <= item <= 6:
            days.add(item)
            continue
        name = str(item).strip().lower()
        if not name or name in ("and",):
            continue
        matches = [i for i, day in enumerate(DAY_NAMES) if day.lower().startswith(name[:3])]
        if len(name) < 3 or not matches:
            raise ValueError(f"'{item}' is not a day of the week.")
        days.add(matches[0])
    if not days:
        raise ValueError("Choose at least one work day.")
    return sorted(days)


def _minutes_value(value, label, low, high):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a number of minutes.")
    try:
        minutes = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number of minutes.") from None
    if not low <= minutes <= high:
        raise ValueError(f"{label} must be between {low} and {high} minutes.")
    return minutes


VALIDATORS = {
    "day_start": lambda v: parse_clock(v, "Start of the working day"),
    "day_end": lambda v: parse_clock(v, "End of the working day"),
    "work_days": _parse_days,
    "focus_minutes": lambda v: _minutes_value(v, "Focus block length", 25, 480),
    "break_minutes": lambda v: _minutes_value(v, "Break length", 0, 120),
}


def get_profile(db_path=DEFAULT_DB_PATH):
    """The saved profile, with defaults for anything not set."""
    planner.initialize_database(db_path)
    profile = dict(DEFAULT_PROFILE)
    with closing(planner._connect(db_path)) as connection:
        _initialize(connection)
        for row in connection.execute("SELECT key, value FROM profile"):
            if row["key"] in DEFAULT_PROFILE:
                try:
                    profile[row["key"]] = json.loads(row["value"])
                except json.JSONDecodeError:
                    pass  # a broken value falls back to the default
    return profile


def update_profile(changes, db_path=DEFAULT_DB_PATH):
    """Validates and saves some profile fields. Returns the full profile.
    Raises ValueError (nothing saved) if any value is invalid."""
    if not isinstance(changes, dict):
        raise ValueError("Profile changes must be an object.")
    unknown = set(changes) - set(VALIDATORS)
    if unknown:
        raise ValueError(f"Unknown preference: {', '.join(sorted(unknown))}.")
    clean = {key: VALIDATORS[key](value) for key, value in changes.items() if value is not None}
    merged = {**get_profile(db_path), **clean}
    if merged["day_start"] >= merged["day_end"]:
        raise ValueError("The working day must end after it starts.")
    if _clock_minutes(merged["day_end"]) - _clock_minutes(merged["day_start"]) < 60:
        raise ValueError("Working hours must be at least one hour long.")
    with closing(planner._connect(db_path)) as connection:
        _initialize(connection)
        for key, value in clean.items():
            connection.execute(
                "INSERT INTO profile (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value)),
            )
        connection.commit()
    return merged


def reset_profile(db_path=DEFAULT_DB_PATH):
    planner.initialize_database(db_path)
    with closing(planner._connect(db_path)) as connection:
        _initialize(connection)
        connection.execute("DELETE FROM profile")
        connection.commit()
    return dict(DEFAULT_PROFILE)


def _clock_minutes(value):
    hours, minutes = value.split(":")
    return int(hours) * 60 + int(minutes)


def clock_time(value):
    """'HH:MM' -> datetime.time."""
    hours, minutes = value.split(":")
    return time(int(hours), int(minutes))


def describe_days(days):
    days = sorted(days)
    if days == list(range(7)):
        return "every day"
    if days == [0, 1, 2, 3, 4]:
        return "Monday to Friday"
    if days == [5, 6]:
        return "weekends"
    return ", ".join(DAY_NAMES[day] for day in days)


def describe_profile(profile):
    return (
        f"works {profile['day_start']}–{profile['day_end']}, {describe_days(profile['work_days'])}; "
        f"focus blocks of {profile['focus_minutes']} min with {profile['break_minutes']}-min breaks"
    )


# --------------------------------------------------------------------------
# Remembered facts
# --------------------------------------------------------------------------

def _clean_fact(text):
    if not isinstance(text, str):
        raise ValueError("A memory must be text.")
    text = " ".join(text.split())
    if not text:
        raise ValueError("A memory can't be empty.")
    if len(text) > MAX_FACT_LENGTH:
        raise ValueError(f"Keep a memory under {MAX_FACT_LENGTH} characters.")
    return text


def list_facts(db_path=DEFAULT_DB_PATH):
    planner.initialize_database(db_path)
    with closing(planner._connect(db_path)) as connection:
        _initialize(connection)
        rows = connection.execute(
            "SELECT id, text, source, created_at FROM memory_facts ORDER BY id"
        ).fetchall()
    return [dict(row) for row in rows]


def add_fact(text, source="user", db_path=DEFAULT_DB_PATH):
    """Saves a fact (ignores exact duplicates). Returns the fact dict."""
    text = _clean_fact(text)
    existing = list_facts(db_path)
    for fact in existing:
        if fact["text"].lower() == text.lower():
            return fact
    if len(existing) >= MAX_FACTS:
        raise ValueError(f"Daybook can remember up to {MAX_FACTS} things. Delete one first.")
    with closing(planner._connect(db_path)) as connection:
        cursor = connection.execute(
            "INSERT INTO memory_facts (text, source, created_at) VALUES (?, ?, ?)",
            (text, source, datetime.now().isoformat(timespec="seconds")),
        )
        connection.commit()
        fact_id = cursor.lastrowid
    return {"id": fact_id, "text": text, "source": source}


def delete_fact(fact_id, db_path=DEFAULT_DB_PATH):
    planner.initialize_database(db_path)
    with closing(planner._connect(db_path)) as connection:
        _initialize(connection)
        deleted = connection.execute("DELETE FROM memory_facts WHERE id = ?", (fact_id,)).rowcount
        connection.commit()
    return bool(deleted)


def find_fact(text, db_path=DEFAULT_DB_PATH):
    """The saved fact that best matches `text` (shares most words), or None."""
    words = set(re.findall(r"[a-z0-9]+", str(text).lower())) - {"i", "a", "the", "my", "am", "is", "to"}
    best, best_score = None, 0
    for fact in list_facts(db_path):
        fact_words = set(re.findall(r"[a-z0-9]+", fact["text"].lower()))
        score = len(words & fact_words)
        if score > best_score:
            best, best_score = fact, score
    return best if best_score >= max(1, len(words) // 2) else None


def memory_prompt(db_path=DEFAULT_DB_PATH):
    """The memory section of the assistant's system prompt."""
    profile = get_profile(db_path)
    lines = [f"What you know about the user (from Daybook's memory): {describe_profile(profile)}."]
    facts = list_facts(db_path)
    if facts:
        lines.append("Things the user asked you to remember:")
        lines += [f"- {fact['text']}" for fact in facts]
    return "\n".join(lines)

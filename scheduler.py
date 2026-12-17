"""Week planner: places open tasks into free time around calendar events.

The logic is plain Python, so every placement can be explained:

1. Free time per day = the user's working hours on their work days (from the
   profile in memory.py) minus calendar events (and, for today, minus the time
   that has already passed).
2. Tasks are placed in priority order: quick overdue tasks (30 min or less)
   first, then tasks due in the next 2 days (they can still be finished on
   time), then other overdue tasks, then later deadlines,
   then tasks without a deadline. All-day events (birthdays, holidays) don't
   block time.
3. Each task takes the earliest free time before its deadline, in focus
   blocks no longer than the user's focus length, with a break after each
   block. A bigger task is split into parts (at least 30 minutes each, or one
   focus block if that is shorter), across days if needed.
4. If a task doesn't fit before its deadline, it gets a warning saying how
   much time is missing.

Tasks the user pinned to a time (by dragging them in the week view) are
placed first, exactly where they were put; the rest is planned around them.
"""

from datetime import datetime, time, timedelta

import memory
import planner
import priority
from planner import DEFAULT_DB_PATH

DEFAULT_ESTIMATE = 60      # minutes, used when a task has no estimate yet
MIN_PART = 30              # don't split tasks into pieces shorter than this
QUICK_OVERDUE = 30       # overdue tasks this short (minutes) are planned first
SAVE_FIRST_DAYS = 2      # tasks due within this many days go before overdue ones
PLAN_DAYS = 7


def _round_up(moment, minutes=15):
    extra = -moment.minute % minutes
    moment = moment.replace(second=0, microsecond=0)
    return moment + timedelta(minutes=extra) if extra else moment


def _subtract(free, busy_start, busy_end):
    """Remove [busy_start, busy_end) from a list of free (start, end) gaps."""
    result = []
    for start, end in free:
        if busy_end <= start or busy_start >= end:
            result.append((start, end))
            continue
        if start < busy_start:
            result.append((start, busy_start))
        if busy_end < end:
            result.append((busy_end, end))
    return result


def _minutes(start, end):
    return int((end - start).total_seconds() // 60)


def _priority_key(task, now):
    """Order: 0) due within the next 2 days (can still be done in time),
    1) already overdue, 2) later deadlines, 3) no deadline.

    Groups with upcoming deadlines go earliest deadline first (that order meets
    the most deadlines); the priority score breaks ties. Overdue and no-deadline
    tasks have no useful deadline order, so they go by priority score."""
    score = -priority.priority_for(task, now)["score"]
    due = planner._local_naive(task["due_at"]) if task["due_at"] else None
    if due is None:
        return (3, score, datetime.max, task["id"])
    if due < now:
        if (task["estimated_minutes"] or DEFAULT_ESTIMATE) <= QUICK_OVERDUE:
            # Quick overdue jobs (pay a bill, send an email) are done first: they
            # barely delay anything else and are already late.
            return (-1, score, due, task["id"])
        return (1, score, due, task["id"])
    if due.date() <= now.date() + timedelta(days=SAVE_FIRST_DAYS):
        return (0, due, score, task["id"])
    return (2, due, score, task["id"])


def _is_all_day(start, end):
    return start.time() == time.min and (end - start) >= timedelta(hours=23)


def _busy_minutes(intervals):
    """Total minutes covered by possibly overlapping intervals."""
    total, current_start, current_end = 0, None, None
    for start, end in sorted(intervals):
        if current_end is None or start > current_end:
            if current_end is not None:
                total += _minutes(current_start, current_end)
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    if current_end is not None:
        total += _minutes(current_start, current_end)
    return total


def build_week_plan(db_path=DEFAULT_DB_PATH, now=None, days=PLAN_DAYS, profile=None):
    now = now or datetime.now()
    today = now.date()
    profile = profile or memory.get_profile(db_path)
    day_start = memory.clock_time(profile["day_start"])
    day_end = memory.clock_time(profile["day_end"])
    work_days = set(profile["work_days"])
    focus = profile["focus_minutes"]
    pause = timedelta(minutes=profile["break_minutes"])
    min_part = min(MIN_PART, focus)

    # Calendar events of the coming days, in local time.
    events = []
    for event in planner.get_calendar_events("upcoming", db_path, now.astimezone()):
        start = planner._local_naive(event["start_at"])
        end = planner._local_naive(event["end_at"]) if event.get("end_at") else start + timedelta(hours=1)
        if end <= start:
            end = start + timedelta(minutes=30)
        events.append({**event, "start": start, "end": end, "all_day": _is_all_day(start, end)})

    # Free gaps per day.
    day_list = []
    for offset in range(days):
        day = today + timedelta(days=offset)
        open_from = datetime.combine(day, day_start)
        if offset == 0:
            open_from = max(open_from, _round_up(now))
        open_until = datetime.combine(day, day_end)
        work_day = day.weekday() in work_days
        # Daybook plans nothing on days off (pinned tasks still go there).
        free = [(open_from, open_until)] if work_day and open_from < open_until else []
        day_events = [e for e in events if e["start"].date() == day]
        for event in day_events:
            if not event["all_day"]:  # birthdays, holidays etc. don't block time
                free = _subtract(free, event["start"], event["end"])
        day_list.append({"date": day, "free": free, "events": day_events, "blocks": [],
                         "work_day": work_day})

    # Place tasks in priority order.
    tasks = sorted(
        (t for t in planner.list_tasks(db_path) if not t["completed"]),
        key=lambda t: _priority_key(t, now),
    )
    warnings = []
    by_date = {day["date"]: day for day in day_list}

    # 1) Tasks the user pinned to a time (by dragging them) go exactly there.
    auto_tasks = []
    for task in tasks:
        pin = planner._local_naive(task["planned_at"]) if task.get("planned_at") else None
        if pin is None:
            auto_tasks.append(task)
            continue
        needed = task["estimated_minutes"] or DEFAULT_ESTIMATE
        end = min(pin + timedelta(minutes=needed),
                  datetime.combine(pin.date() + timedelta(days=1), time.min))
        if end <= now:
            auto_tasks.append(task)  # pinned time has passed and it isn't done: plan it again
            continue
        day = by_date.get(pin.date())
        if day is None:
            continue  # pinned to a day after this week: it's planned, just not shown
        due = planner._local_naive(task["due_at"]) if task["due_at"] else None
        overdue = bool(due and due < now)
        day["free"] = _subtract(day["free"], pin, end + pause)
        day["blocks"].append(_block(task, pin, end, 1, 1, overdue, pinned=True))
        # A task pinned to start exactly at its deadline ("call the bank at 10")
        # is an appointment, not late work.
        if due and not overdue and end > due and pin != due:
            warnings.append({
                "task_id": task["id"], "title": task["title"],
                "message": f"is planned to finish after its deadline ({planner.describe_deadline(task['due_at'], now)})",
            })

    # 2) Everything else goes into the earliest free time, in priority order.
    for task in auto_tasks:
        needed = task["estimated_minutes"] or DEFAULT_ESTIMATE
        due = planner._local_naive(task["due_at"]) if task["due_at"] else None
        overdue = bool(due and due < now)
        limit = None if (due is None or overdue) else due
        remaining = needed
        parts = []
        for day in day_list:
            if remaining <= 0:
                break
            new_free = []
            for start, end in day["free"]:
                usable_end = min(end, limit) if limit else end
                cursor = start
                # Fill this gap with focus blocks, each followed by a break.
                while remaining > 0 and cursor < usable_end:
                    take = min(remaining, _minutes(cursor, usable_end), focus)
                    # Avoid tiny fragments unless it finishes the task.
                    if take < remaining and take < min_part:
                        break
                    block_end = cursor + timedelta(minutes=take)
                    parts.append((day, cursor, block_end))
                    remaining -= take
                    cursor = block_end + pause
                if cursor < end:
                    new_free.append((cursor, end))
            day["free"] = new_free
        for number, (day, start, end) in enumerate(parts, 1):
            day["blocks"].append(_block(task, start, end, number, len(parts), overdue))
        if remaining > 0:
            short = remaining
            if due and not overdue:
                reason = (f"doesn't fit before its deadline ({planner.describe_deadline(task['due_at'], now)}): "
                          f"{_hours(short)} short")
            else:
                reason = f"no free time left in the next {days} days ({_hours(short)} unplanned)"
            warnings.append({"task_id": task["id"], "title": task["title"], "message": reason})

    result_days = []
    for day in day_list:
        task_minutes = sum(_minutes(planner._local_naive(b["start_at"]), planner._local_naive(b["end_at"]))
                           for b in day["blocks"])
        day_begin = datetime.combine(day["date"], time.min)
        day_finish = day_begin + timedelta(days=1)
        event_minutes = _busy_minutes(
            (max(e["start"], day_begin), min(e["end"], day_finish))
            for e in day["events"]
            if not e["all_day"]
        )
        result_days.append({
            "date": day["date"].isoformat(),
            "events": [
                {
                    "id": e["id"],
                    "editable": e["provider"] in planner.EDITABLE_EVENT_PROVIDERS,
                    "title": e["title"],
                    "start_at": e["start"].isoformat(timespec="minutes"),
                    "end_at": e["end"].isoformat(timespec="minutes"),
                    "provider": e["provider"],
                    "location": e.get("location") or "",
                    "all_day": e["all_day"],
                }
                for e in day["events"]
            ],
            "blocks": sorted(day["blocks"], key=lambda b: b["start_at"]),
            "task_minutes": task_minutes,
            "event_minutes": event_minutes,
            "free_minutes": sum(_minutes(s, e) for s, e in day["free"]),
            "work_day": day["work_day"],
        })
    return {
        "days": result_days,
        "warnings": warnings,
        "day_start": day_start.strftime("%H:%M"),
        "day_end": day_end.strftime("%H:%M"),
        "default_estimate": DEFAULT_ESTIMATE,
        "profile": profile,
    }


def _block(task, start, end, part, parts, overdue, pinned=False):
    return {
        "task_id": task["id"],
        "title": task["title"],
        "start_at": start.isoformat(timespec="minutes"),
        "end_at": end.isoformat(timespec="minutes"),
        "part": part,
        "parts": parts,
        "overdue": overdue,
        "pinned": pinned,
        "estimated": task["estimated_minutes"] is not None,
        "estimated_minutes": task["estimated_minutes"],
        "due_at": task["due_at"],
        "planned_at": task.get("planned_at"),
        "priority": priority.priority_for(task)["level"],
    }


def _hours(minutes):
    hours, rest = divmod(int(minutes), 60)
    if hours and rest:
        return f"{hours} h {rest} min"
    return f"{hours} h" if hours else f"{rest} min"

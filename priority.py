"""Effort estimates and priority for Daybook tasks.

Two halves, kept apart on purpose:

* The AI only *estimates*: how long a task takes and how important it is
  (1-5), returned as JSON that Python validates. If Ollama is unavailable or
  replies with nonsense, a simple keyword guess is used instead and marked as
  a guess, so the app never waits on, or crashes because of, the model.
* Python *decides* the priority with a transparent score (0-100) built from
  the deadline, the time the task takes, and its importance. Every point is
  listed as a reason, so the user can see why a task is "High".

Anything the user sets (estimate, importance, priority) wins: the AI never
overwrites a value whose source is "user".
"""

import json
import queue
import re
import threading
from datetime import datetime

import planner
from planner import DEFAULT_DB_PATH, MODEL, OLLAMA_URL

LEVELS = ("high", "medium", "low")
HIGH_FROM = 70
MEDIUM_FROM = 40
DEFAULT_IMPORTANCE = 3
DEFAULT_MINUTES = 60
ESTIMATE_TIMEOUT = 180

IMPORTANCE_WORDS = {1: "optional", 2: "minor", 3: "normal", 4: "important", 5: "critical"}


# --------------------------------------------------------------------------
# Priority score (pure Python, explainable)
# --------------------------------------------------------------------------

def _hours(minutes):
    return minutes / 60


def _urgency(task, now, minutes):
    """Points for how soon the task must be done, based on *slack*: the time
    left before the deadline minus the time the task itself takes."""
    if not task.get("due_at"):
        return 5, "no deadline +5"
    due = planner._local_naive(task["due_at"])
    left = (due - now).total_seconds() / 3600
    if left < 0:
        return 60, "overdue +60"
    slack = left - _hours(minutes)
    if slack <= 0:
        return 60, "not enough time left before the deadline +60"
    for limit, points, label in (
        (24, 50, "due within a day"),
        (48, 40, "due within 2 days"),
        (72, 30, "due within 3 days"),
        (24 * 7, 20, "due this week"),
    ):
        if slack < limit:
            return points, f"{label} +{points}"
    return 10, "deadline more than a week away +10"


def priority_for(task, now=None):
    """Returns {"score", "level", "reasons", "overridden"} for a task dict."""
    now = now or datetime.now()
    minutes = task.get("estimated_minutes") or DEFAULT_MINUTES
    importance = task.get("importance") or DEFAULT_IMPORTANCE

    urgency, urgency_reason = _urgency(task, now, minutes)
    importance_points = round((importance - 1) * 7.5)
    reasons = [urgency_reason]
    if not task.get("importance"):
        reasons.append(f"importance not set yet, assumed normal +{importance_points}")
    elif importance_points:
        reasons.append(
            f"importance {importance}/5 ({IMPORTANCE_WORDS[importance]}) +{importance_points}"
        )
    # Only a real estimate earns the quick-win bonus.
    quick = 0
    if task.get("estimated_minutes"):
        quick = 10 if minutes <= 30 else 5 if minutes <= 120 else 0
    if quick:
        label = "quick win" if minutes <= 30 else "short task"
        reasons.append(f"{label} ({minutes} min) +{quick}")
    score = max(0, min(100, urgency + importance_points + quick))
    level = "high" if score >= HIGH_FROM else "medium" if score >= MEDIUM_FROM else "low"

    override = task.get("priority_override")
    if override in LEVELS:
        reasons.insert(0, f"set to {override} by you (score would be {score}, {level})")
        level = override
    return {
        "score": score,
        "level": level,
        "reasons": reasons,
        "overridden": override in LEVELS,
    }


def with_priority(task, now=None):
    """A copy of the task dict with a "priority" entry added."""
    return {**task, "priority": priority_for(task, now)}


LEVEL_RANK = {"high": 0, "medium": 1, "low": 2}


def sort_key(task, now=None):
    """Most pressing first: level (so overrides count), then score, then deadline."""
    info = task.get("priority") or priority_for(task, now)
    return (LEVEL_RANK[info["level"]], -info["score"], task.get("due_at") or "9999", task["id"])


def recommend(tasks, now=None):
    """The open task to start with, or None."""
    open_tasks = [task for task in tasks if not task.get("completed")]
    if not open_tasks:
        return None
    return min(open_tasks, key=lambda task: sort_key(task, now))


# --------------------------------------------------------------------------
# AI estimate (JSON from Ollama, validated) with a keyword fallback
# --------------------------------------------------------------------------

ESTIMATE_SCHEMA = {
    "type": "object",
    "properties": {
        "estimated_minutes": {"type": "integer"},
        "importance": {"type": "integer"},
        "reason": {"type": "string"},
    },
    "required": ["estimated_minutes", "importance", "reason"],
}

ESTIMATE_PROMPT = """You estimate tasks for a student's daily planner.
Reply with JSON only: {{"estimated_minutes": <integer>, "importance": <1-5>, "reason": "<one short sentence>"}}

estimated_minutes: realistic focused working time for one person, between 5 and 1440.
  Small errands and calls: 5-30. Emails: 10-20. Homework or a bug fix: 60-180.
  Reports, essays, exam revision: several hours (240-900).
importance: how much it matters if this is not done well or on time.
  1 optional, 2 minor, 3 normal, 4 important (grades, money, work), 5 critical (exams, legal, health).
Do not consider the deadline; that is handled separately.

Task: {title}
Details: {description}"""

# Used when the AI is unavailable. First match wins; checked against the title
# and description in lower case.
GUESS_RULES = [
    (r"\b(exam|thesis|dissertation)\b", 600, 5),
    (r"\b(report|essay|revis\w*|study|presentation|project)\b", 240, 4),
    (r"\b(assignment|homework|lab|bug|fix|code|implement)\b", 120, 4),
    (r"\b(bill|pay|rent|tax|bank|doctor|dentist|appointment|visa)\b", 20, 4),
    (r"\b(email|e-mail|mail|reply|call|phone|text|message|book|order)\b", 15, 3),
    (r"\b(read|review|prepare|plan|agenda|meeting)\b", 45, 3),
    (r"\b(clean|laundry|groceries|shop\w*|cook|tidy|dishes)\b", 45, 2),
    (r"\b(gym|workout|run|walk|movie|game)\b", 60, 1),
]


def guess_estimate(title, description=None):
    text = f"{title} {description or ''}".lower()
    for pattern, minutes, importance in GUESS_RULES:
        if re.search(pattern, text):
            return {
                "estimated_minutes": minutes,
                "importance": importance,
                "reason": "Rough guess from keywords (the AI was unavailable).",
            }
    return {
        "estimated_minutes": DEFAULT_MINUTES,
        "importance": DEFAULT_IMPORTANCE,
        "reason": "Rough default guess (the AI was unavailable).",
    }


def parse_estimate(content):
    """Validates the model's JSON. Returns a clean dict or raises ValueError."""
    if isinstance(content, str):
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            raise ValueError("no JSON object in the reply")
        data = json.loads(match.group(0))
    else:
        data = content
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    try:
        minutes = int(round(float(data["estimated_minutes"])))
        importance = int(round(float(data["importance"])))
    except (KeyError, TypeError, ValueError):
        raise ValueError("missing or non-numeric fields") from None
    if minutes <= 0:
        raise ValueError("estimate must be positive")
    reason = str(data.get("reason") or "").strip().replace("\n", " ")
    return {
        # Clamp rather than reject: "2000 minutes" still means "very long".
        "estimated_minutes": max(5, min(1440, minutes)),
        "importance": max(1, min(5, importance)),
        "reason": reason[:200] or "No reason given.",
    }


def _client():
    import ollama

    return ollama.Client(host=OLLAMA_URL, timeout=ESTIMATE_TIMEOUT)


def ask_model(title, description=None, model=None, client=None):
    """Asks Ollama for an estimate. Tries twice, then raises ValueError."""
    client = client or _client()
    prompt = ESTIMATE_PROMPT.format(title=title, description=description or "(none)")
    last_error = None
    for _ in range(2):
        try:
            response = client.chat(
                model=model or MODEL,
                messages=[{"role": "user", "content": prompt}],
                format=ESTIMATE_SCHEMA,
                options={"temperature": 0, "num_ctx": planner.NUM_CTX},
                keep_alive="30m",
            )
            message = response["message"] if isinstance(response, dict) else response.message
            content = message["content"] if isinstance(message, dict) else message.content
            return parse_estimate(content)
        except Exception as error:  # bad JSON, Ollama down, timeouts: all recoverable
            last_error = error
    raise ValueError(f"the AI could not estimate this task ({last_error})")


def estimate_task(task_id, db_path=DEFAULT_DB_PATH, overwrite=False, model=None, client=None):
    """Estimates one task and saves the result.

    overwrite=False (automatic, after adding a task) only fills values the user
    has not set. overwrite=True ("Estimate with AI" button / agent tool) replaces
    both values, since the user asked for a fresh estimate.
    Returns the updated task, or None if it no longer exists. Never raises for
    AI problems: it falls back to a keyword guess.
    """
    task = planner.get_task(task_id, db_path)
    if task is None:
        return None
    try:
        result = ask_model(task["title"], task.get("description"), model=model, client=client)
        source = "ai"
    except ValueError:
        result = guess_estimate(task["title"], task.get("description"))
        source = "guess"

    # The user might have edited the task while the model was thinking.
    task = planner.get_task(task_id, db_path)
    if task is None:
        return None
    fields = {"ai_reason": result["reason"], "estimate_status": None}
    if overwrite or task.get("estimate_source") != "user" or task.get("estimated_minutes") is None:
        fields["estimated_minutes"] = result["estimated_minutes"]
        fields["estimate_source"] = source
    if overwrite or task.get("importance_source") != "user" or task.get("importance") is None:
        fields["importance"] = result["importance"]
        fields["importance_source"] = source
    return planner.set_task_fields(task_id, fields, db_path)


# --------------------------------------------------------------------------
# Background worker: the UI never waits for the model
# --------------------------------------------------------------------------

class EstimateWorker(threading.Thread):
    """One thread, one queue: estimates run one at a time so a CPU-only Ollama
    is not flooded, and the request that added the task returns immediately."""

    def __init__(self, db_path=DEFAULT_DB_PATH):
        super().__init__(daemon=True, name="estimate-worker")
        self.db_path = db_path
        self.jobs = queue.Queue()
        self.queued = set()
        self.lock = threading.Lock()

    def submit(self, task_id, overwrite=False):
        """Queues a task; marks it pending so the UI can show 'Estimating…'."""
        with self.lock:
            if task_id in self.queued:
                return False
            self.queued.add(task_id)
        planner.set_task_fields(task_id, {"estimate_status": "pending"}, self.db_path)
        self.jobs.put((task_id, overwrite))
        return True

    def run(self):
        while True:
            task_id, overwrite = self.jobs.get()
            try:
                estimate_task(task_id, self.db_path, overwrite=overwrite)
            except Exception as error:  # e.g. database locked; never kill the thread
                print(f"[estimates] task {task_id} failed: {error}", flush=True)
                try:
                    planner.set_task_fields(task_id, {"estimate_status": "failed"}, self.db_path)
                except Exception:
                    pass
            finally:
                with self.lock:
                    self.queued.discard(task_id)


def clear_stale_pending(db_path=DEFAULT_DB_PATH):
    """At startup: tasks left 'pending' by a previous run are queued again by
    the caller; this returns their IDs."""
    planner.initialize_database(db_path)
    return [
        task["id"]
        for task in planner.list_tasks(db_path)
        if task.get("estimate_status") == "pending" and not task["completed"]
    ]


_worker = None
_worker_lock = threading.Lock()


def start_worker(db_path=DEFAULT_DB_PATH):
    """Starts the background estimator (once) and re-queues tasks a previous
    run left half-estimated. Called by app.main()."""
    global _worker
    with _worker_lock:
        if _worker is None:
            _worker = EstimateWorker(db_path)
            _worker.start()
    for task_id in clear_stale_pending(db_path):
        _worker.submit(task_id)
    return _worker


def queue_estimate(task_id, overwrite=False):
    """Queues an estimate if the worker runs (the web app). Returns False when
    it doesn't (tests, scripts): nothing happens then."""
    if _worker is None:
        return False
    return _worker.submit(task_id, overwrite)


def needs_estimate(task):
    """True when the task is open and still misses an AI or user value."""
    if task.get("completed"):
        return False
    return (
        task.get("estimate_source") not in ("user", "ai")
        or task.get("importance_source") not in ("user", "ai")
    )

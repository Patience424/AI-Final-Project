"""Daybook's Ollama tool-calling agent.

The model never sees the database directly. It calls the tools below, Python
runs them against the local SQLite planner, and the results go back to the
model as tool messages. Every step is guarded so a bad model reply, an unknown
tool, malformed arguments or a stopped Ollama never crashes the app: the user
always gets a readable message.
"""

import json
import re
from datetime import datetime, timedelta

import memory
import planner
import priority
from planner import DEFAULT_DB_PATH, MODEL, OLLAMA_URL, OllamaError

MAX_TOOL_ROUNDS = 6
MAX_HISTORY_MESSAGES = 8      # recent messages sent word for word
MAX_SUMMARY_MESSAGES = 16     # older messages, condensed into a short summary
REQUEST_TIMEOUT = 300


# --------------------------------------------------------------------------
# Tool schemas (what the model sees)
# --------------------------------------------------------------------------

def _tool(name, description, properties=None, required=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
            },
        },
    }


CONFIRM_HELP = (
    "The task's current title exactly as list_tasks showed it. Used to check that "
    "the ID points to the task the user means."
)
DEADLINE_HELP = (
    "Deadline as 'YYYY-MM-DD HH:MM' (preferred), or 'today', 'tomorrow', a "
    "weekday, or 'in N days', optionally with a time like '6pm'."
)

TOOLS = [
    _tool(
        "list_tasks",
        "Look up the user's open (not completed) tasks with their IDs and deadlines. "
        "Call this before answering any question about tasks, deadlines or what to do.",
        {
            "scope": {
                "type": "string",
                "enum": ["today", "upcoming", "overdue", "all"],
                "description": "today = due today, overdue or no deadline; upcoming = due "
                "in the next `days` days; overdue = past deadline; all = every open task.",
            },
            "days": {
                "type": "integer",
                "description": "For scope 'upcoming': how many days ahead to look (default 7).",
            },
        },
        ["scope"],
    ),
    _tool(
        "list_calendar_events",
        "Look up fixed calendar commitments (lectures, meetings, shifts) from the "
        "user's connected calendars.",
        {
            "scope": {
                "type": "string",
                "enum": ["today", "upcoming"],
                "description": "today = today only; upcoming = the next 7 days.",
            }
        },
        ["scope"],
    ),
    _tool(
        "add_task",
        "Save a new task for the user. Only call this when the user asks to add a task.",
        {
            "title": {"type": "string", "description": "Short task title."},
            "deadline": {"type": "string", "description": "Optional. " + DEADLINE_HELP},
            "estimated_minutes": {
                "type": "integer",
                "description": "Optional. How long the task will take, in minutes.",
            },
        },
        ["title"],
    ),
    _tool(
        "complete_task",
        "Mark a task as done. Use the task ID and current title from list_tasks.",
        {
            "task_id": {"type": "integer", "description": "ID of the task."},
            "task_title": {"type": "string", "description": CONFIRM_HELP},
        },
        ["task_id", "task_title"],
    ),
    _tool(
        "update_task",
        "Change a task's title or deadline. Use the task ID and current title from list_tasks.",
        {
            "task_id": {"type": "integer", "description": "ID of the task."},
            "task_title": {"type": "string", "description": CONFIRM_HELP},
            "title": {"type": "string", "description": "Optional new title."},
            "deadline": {"type": "string", "description": "Optional new deadline. " + DEADLINE_HELP},
            "estimated_minutes": {
                "type": "integer",
                "description": "Optional new estimate of how long the task takes, in minutes.",
            },
            "remove_deadline": {
                "type": "boolean",
                "description": "Set true to remove the task's deadline.",
            },
            "importance": {
                "type": "integer",
                "description": "Optional. How important the task is: 1 optional, 2 minor, "
                "3 normal, 4 important, 5 critical.",
            },
            "priority": {
                "type": "string",
                "enum": ["high", "medium", "low", "auto"],
                "description": "Optional. Only when the user explicitly sets the priority. "
                "'auto' lets Daybook calculate it again.",
            },
        },
        ["task_id", "task_title"],
    ),
    _tool(
        "update_memory",
        "Save the user's lasting planning preferences or something they ask you to "
        "remember, so Daybook uses it in future conversations and when planning the "
        "week. Only call this when the user states a preference about how they work "
        "or explicitly asks you to remember or forget something. Never store tasks "
        "here (use add_task).",
        {
            "day_start": {"type": "string", "description": "Start of the working day, e.g. '08:30'."},
            "day_end": {"type": "string", "description": "End of the working day, e.g. '18:00'."},
            "work_days": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Days the user wants to plan work on, e.g. ['Monday', 'Tuesday'].",
            },
            "focus_minutes": {
                "type": "integer",
                "description": "How long the user can focus in one study block, in minutes.",
            },
            "break_minutes": {
                "type": "integer",
                "description": "Break the user wants between blocks, in minutes.",
            },
            "remember": {
                "type": "string",
                "description": "A short fact to remember, in the user's words, e.g. "
                "'Statistics is my hardest course'.",
            },
            "forget": {"type": "string", "description": "A remembered fact to delete."},
        },
    ),
    _tool(
        "estimate_task",
        "Ask for a fresh AI estimate of how long a task takes and how important it is. "
        "Only call this when the user asks to estimate a task. Use the task ID and "
        "current title from list_tasks.",
        {
            "task_id": {"type": "integer", "description": "ID of the task."},
            "task_title": {"type": "string", "description": CONFIRM_HELP},
        },
        ["task_id", "task_title"],
    ),
    _tool(
        "delete_task",
        "Permanently delete a task. Only call this when the user explicitly asks to "
        "delete or remove a task. Use the task ID and current title from list_tasks.",
        {
            "task_id": {"type": "integer", "description": "ID of the task."},
            "task_title": {"type": "string", "description": CONFIRM_HELP},
        },
        ["task_id", "task_title"],
    ),
]

TOOL_STATUS = {
    "list_tasks": "Checking your tasks…",
    "list_calendar_events": "Checking your calendar…",
    "add_task": "Adding the task…",
    "complete_task": "Marking the task done…",
    "update_task": "Updating the task…",
    "delete_task": "Deleting the task…",
    "estimate_task": "Estimating the task…",
    "update_memory": "Saving that to memory…",
}
CHANGING_TOOLS = {"add_task", "complete_task", "update_task", "delete_task", "estimate_task",
                  "update_memory"}


# --------------------------------------------------------------------------
# Tool implementations (what actually runs). They return text for the model
# and never raise: errors come back as "Error: …" so the model can recover.
# --------------------------------------------------------------------------

def _int_arg(arguments, name):
    value = arguments.get(name)
    if isinstance(value, bool):
        raise ValueError(f"'{name}' must be a task ID number.")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' must be a task ID number from list_tasks.") from None


_COMMON_WORDS = {"the", "and", "for", "with", "from", "this", "that", "task", "about", "week", "your", "my"}


def _words(text):
    return {
        word
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if len(word) >= 3 and word not in _COMMON_WORDS
    }


def _stems(text):
    """Words with a plural 's' removed, so 'bills' matches 'bill'."""
    return {w[:-1] if w.endswith("s") and len(w) > 4 else w for w in _words(text)}


def _mentioned(task, request_text):
    """Does the user's request (or the recent conversation) refer to this task,
    by its number or by a word from its title?"""
    if re.search(rf"#\s*{task['id']}\b", request_text):
        return True
    return bool(_stems(task["title"]) & _stems(request_text))


def _confirmed_task(arguments, db_path, request_text=None):
    """Load the task by ID and make sure it is the task the user means.

    Two checks, both in Python so they don't depend on the model:
    1. The title the model gives must match the ID (models sometimes guess IDs).
    2. The user's request or the recent conversation must refer to the task
       (a model once deleted an unrelated "most urgent" task when asked to
       delete the dentist task).
    """
    task_id = _int_arg(arguments, "task_id")
    task = planner.get_task(task_id, db_path)
    if task is None:
        raise ValueError(f"there is no task #{task_id}. Call list_tasks to see the IDs.")
    given = arguments.get("task_title")
    if not isinstance(given, str) or not given.strip():
        raise ValueError(
            "task_title is required to confirm which task you mean. Call list_tasks "
            "and pass the task's ID and title."
        )
    actual = task["title"]
    if not (
        given.strip().lower() in actual.lower()
        or actual.lower() in given.strip().lower()
        or _words(given) & _words(actual)
    ):
        raise ValueError(
            f"task #{task_id} is '{actual}', not '{given.strip()}'. Nothing was "
            "changed. Call list_tasks to find the right ID."
        )
    if request_text is not None and not _mentioned(task, request_text):
        raise ValueError(
            f"the user didn't ask about task #{task_id} '{actual}'. Nothing was "
            "changed. Only change the task the user named; if it's unclear which "
            "task they mean, ask them."
        )
    return task


def _task_line(task, now, with_priority=True):
    line = f"#{task['id']} {task['title']}: {planner.describe_deadline(task['due_at'], now)}"
    if task.get("estimated_minutes"):
        line += f" (takes about {_duration(task['estimated_minutes'])})"
    if with_priority and not task.get("completed"):
        info = priority.priority_for(task, now)
        reasons = "; ".join(info["reasons"])
        line += f" [priority {info['level']}, score {info['score']}: {reasons}]"
    return line


def _duration(minutes):
    hours, rest = divmod(int(minutes), 60)
    if hours and rest:
        return f"{hours} h {rest} min"
    return f"{hours} h" if hours else f"{rest} min"


def tool_list_tasks(arguments, db_path, now, request_text=None):
    scope = arguments.get("scope") or "all"
    if scope not in ("today", "upcoming", "overdue", "all"):
        return "Error: scope must be one of today, upcoming, overdue, all."
    days = arguments.get("days") or 7
    try:
        days = max(1, min(int(days), 365))
    except (TypeError, ValueError):
        days = 7
    tasks = planner.get_saved_tasks(scope, db_path, now, days=days)
    if not tasks:
        return f"No open tasks for scope '{scope}'."
    tasks = sorted(tasks, key=lambda task: priority.sort_key(task, now))
    lines = [_task_line(task, now) for task in tasks]
    return (
        f"Open tasks ({scope}), highest priority first. The first one is the "
        "recommended task to start with:\n" + "\n".join(lines)
    )


def tool_list_calendar_events(arguments, db_path, now, request_text=None):
    scope = arguments.get("scope") or "upcoming"
    if scope not in ("today", "upcoming"):
        scope = "upcoming"
    events = planner.get_calendar_events(scope, db_path, now.astimezone())
    if not events:
        return f"No calendar events ({scope})."
    lines = []
    for event in events:
        line = f"{planner.describe_event(event, now)}: {event['title']}"
        if event.get("location"):
            line += f" ({event['location']})"
        lines.append(line)
    return f"Calendar events ({scope}):\n" + "\n".join(lines)


def tool_add_task(arguments, db_path, now, request_text=None):
    title = arguments.get("title")
    if not isinstance(title, str) or not title.strip():
        return "Error: a task title is required."
    deadline = arguments.get("deadline")
    due_at = planner.parse_deadline(deadline, now) if deadline else None
    task = planner.create_task(
        title, due_at, db_path, estimated_minutes=arguments.get("estimated_minutes")
    )
    line = f"Added task {_task_line(task, now, with_priority=False)}"
    if priority.queue_estimate(task["id"]):
        line += ". Daybook is estimating its effort and priority in the background."
    return line


def tool_complete_task(arguments, db_path, now, request_text=None):
    task_id = _confirmed_task(arguments, db_path, request_text)["id"]
    task = planner.set_task_completed(task_id, True, db_path)
    if task is None:
        return f"Error: there is no task #{task_id}. Call list_tasks to see the IDs."
    return f"Marked task #{task_id} '{task['title']}' as done."


def tool_update_task(arguments, db_path, now, request_text=None):
    task_id = _confirmed_task(arguments, db_path, request_text)["id"]
    deadline = arguments.get("deadline")
    due_at = planner.parse_deadline(deadline, now) if deadline else None
    task = planner.update_task(
        task_id,
        title=arguments.get("title") or None,
        due_at=due_at,
        clear_deadline=bool(arguments.get("remove_deadline")),
        db_path=db_path,
        estimated_minutes=arguments.get("estimated_minutes") or None,
    )
    if task is not None and (arguments.get("importance") or arguments.get("priority")):
        level = arguments.get("priority")
        task = planner.set_task_details(
            task_id,
            importance=arguments.get("importance") or None,
            priority_override=("" if level == "auto" else level) if level else None,
            db_path=db_path,
        )
    if task is None:
        return f"Error: there is no task #{task_id}. Call list_tasks to see the IDs."
    return f"Updated task {_task_line(task, now)}"


def tool_estimate_task(arguments, db_path, now, request_text=None):
    task_id = _confirmed_task(arguments, db_path, request_text)["id"]
    task = priority.estimate_task(task_id, db_path, overwrite=True)
    if task is None:
        return f"Error: there is no task #{task_id}. Call list_tasks to see the IDs."
    source = "AI estimate" if task["estimate_source"] == "ai" else "rough guess (the AI estimate failed)"
    return (
        f"Estimated task {_task_line(task, now)}. Importance {task['importance']}/5. "
        f"{source}: {task['ai_reason']}"
    )


def tool_delete_task(arguments, db_path, now, request_text=None):
    task = _confirmed_task(arguments, db_path, request_text)
    task_id = task["id"]
    if not planner.delete_task(task_id, db_path):
        return f"Error: there is no task #{task_id}. Call list_tasks to see the IDs."
    return f"Deleted task #{task_id} '{task['title']}'."


# The user must have said something about how they work (or asked to
# remember/forget) before the model may change the memory.
_PREFERENCE_CUE = re.compile(
    r"\b(remember|forget|prefer\w*|usually|always|never|normally|work\w*|hours?|start\w*|"
    r"finish|stop|end|study|focus|concentrat\w*|break|pause|block|days?|weekends?|weekdays?|"
    r"morning|afternoon|evening|night|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"i'?m|i am|my|note)\b",
    re.IGNORECASE,
)


_DAY_PHRASES = [
    (re.compile(r"\b(week ?days|monday (?:to|till|until|through|-) ?friday|mon ?- ?fri)\b", re.I), "weekdays"),
    (re.compile(r"\b(week ?ends?|saturdays? and sundays?)\b", re.I), "weekends"),
    (re.compile(r"\b(every ?day|all week|7 days a week|daily)\b", re.I), "every day"),
]


def _days_from_text(text):
    """'weekdays' / 'weekends' / 'every day' in the user's words, if exactly one."""
    found = {days for pattern, days in _DAY_PHRASES if pattern.search(text)}
    return found.pop() if len(found) == 1 else None


def tool_update_memory(arguments, db_path, now, request_text=None):
    request_text = request_text or ""
    if not _PREFERENCE_CUE.search(request_text):
        return ("Error: the user didn't state a preference or ask you to remember anything, "
                "so nothing was saved. Don't call update_memory unless they do.")
    keys = ("day_start", "day_end", "work_days", "focus_minutes", "break_minutes")
    changes = {key: arguments[key] for key in keys if arguments.get(key) not in (None, "", [])}
    if changes and "work_days" not in changes:
        # Small models often drop "on weekdays" while saving the hours.
        days = _days_from_text(request_text)
        if days:
            changes["work_days"] = days
    done = []
    if changes:
        profile = memory.update_profile(changes, db_path)
        done.append(f"Saved preferences: {memory.describe_profile(profile)}.")
    fact = arguments.get("remember")
    if isinstance(fact, str) and fact.strip():
        # Only remember what the user actually said: most of the fact's words
        # must appear in their message (stops the model inventing memories).
        words = _stems(fact)
        if words and len(words & _stems(request_text)) * 2 < len(words):
            return ("Error: that memory doesn't match what the user said. Save their own "
                    "words, or ask them what to remember.")
        saved = memory.add_fact(fact, "chat", db_path)
        done.append(f"Remembered: '{saved['text']}'.")
    forget = arguments.get("forget")
    if isinstance(forget, str) and forget.strip():
        match = memory.find_fact(forget, db_path)
        if match is None:
            done.append(f"No saved memory matches '{forget.strip()}'.")
        else:
            memory.delete_fact(match["id"], db_path)
            done.append(f"Forgot: '{match['text']}'.")
    if not done:
        return "Error: give at least one preference, or something to remember or forget."
    return " ".join(done)


TOOL_FUNCTIONS = {
    "list_tasks": tool_list_tasks,
    "list_calendar_events": tool_list_calendar_events,
    "add_task": tool_add_task,
    "complete_task": tool_complete_task,
    "update_task": tool_update_task,
    "delete_task": tool_delete_task,
    "estimate_task": tool_estimate_task,
    "update_memory": tool_update_memory,
}


def execute_tool(name, arguments, db_path=DEFAULT_DB_PATH, now=None, request_text=None):
    """Run one tool call safely and return its text result."""
    now = now or datetime.now()
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return f"Error: unknown tool '{name}'. Available tools: {', '.join(TOOL_FUNCTIONS)}."
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return "Error: the tool arguments were not valid JSON."
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return "Error: the tool arguments must be a JSON object."
    try:
        return function(arguments, db_path, now, request_text)
    except ValueError as error:
        return f"Error: {error}"
    except Exception as error:  # last line of defence: the demo must not crash
        print(f"Tool {name} failed:", repr(error))
        return f"Error: the {name} tool failed unexpectedly. Try again or ask differently."


# --------------------------------------------------------------------------
# Prompt and history
# --------------------------------------------------------------------------

def build_system_prompt(now, db_path=None, earlier=None):
    week = ", ".join(
        f"{(now + timedelta(days=offset)):%a} = {(now + timedelta(days=offset)):%Y-%m-%d}"
        for offset in range(7)
    )
    prompt = (
        "You are Daybook, a concise, supportive daily-planning assistant that runs "
        "locally on the user's computer.\n"
        f"Right now it is {now:%A} {now.day} {now:%B %Y}, {now:%H:%M}. "
        f"The next 7 days are: {week}.\n\n"
        "Rules:\n"
        "- Always use the tools to read or change tasks and calendar events. Never "
        "answer from memory and never invent tasks, events or deadlines.\n"
        "- Tool results already state deadlines in plain words (e.g. 'OVERDUE by 1 "
        "day', 'due tomorrow at 10:00'). Repeat that wording; don't recalculate dates.\n"
        "- OVERDUE tasks are the most urgent. Calendar events are fixed commitments, "
        "not tasks.\n"
        "- Each task has a priority (high/medium/low) and a score calculated by "
        "Daybook from its deadline, effort and importance. When asked what to start "
        "with, call list_tasks with scope 'all', recommend the FIRST task it lists, "
        "and explain why using its priority reasons in one or two sentences.\n"
        "- Only add, change, complete or delete tasks when the user asks you to. "
        "Before changing one, call list_tasks in this turn to get its exact ID and "
        "title; never guess an ID. Confirm what you changed.\n"
        "- When you mention a task, include its ID, e.g. '#12 Pay phone bill'.\n"
        "- Don't announce that you are going to use a tool; just use it.\n"
        "- When the user tells you a lasting preference (working hours, work days, "
        "how long they can focus, breaks) or asks you to remember or forget "
        "something, call update_memory. Use what you remember to personalise advice, "
        "e.g. suggest hard tasks at the time of day they prefer.\n"
        "- Keep answers short: a few sentences or a short list."
    )
    if db_path is not None:
        try:
            prompt += "\n\n" + memory.memory_prompt(db_path)
        except Exception as error:  # memory is a bonus: never block the answer
            print("Could not load memory:", repr(error))
    if earlier:
        prompt += "\n\n" + earlier
    return prompt


def _clean_history(history):
    """Only user/assistant text messages (drops injected system messages etc.)."""
    cleaned = []
    for message in history or []:
        if not isinstance(message, dict):
            continue
        role, content = message.get("role"), message.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            cleaned.append({"role": role, "content": content.strip()[:2000]})
    return cleaned


def trim_history(history):
    """Keep the last few user/assistant text turns so the context stays small."""
    return _clean_history(history)[-MAX_HISTORY_MESSAGES:]


def _shorten(text, limit):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def summarize_history(history):
    """Condense the messages that trim_history drops into a few short lines.

    Done in Python rather than by the model: it costs nothing on a CPU-only
    laptop and can't invent things. The model still knows what was discussed
    earlier (questions in full-ish, answers as their first sentence)."""
    older = _clean_history(history)[:-MAX_HISTORY_MESSAGES]
    if not older:
        return None
    skipped = max(0, len(older) - MAX_SUMMARY_MESSAGES)
    lines = ["Summary of the earlier conversation (oldest first; task data may have "
             "changed since, so use the tools for anything current):"]
    if skipped:
        lines.append(f"- ({skipped} even older messages left out)")
    for message in older[-MAX_SUMMARY_MESSAGES:]:
        if message["role"] == "user":
            lines.append(f"- User asked: {_shorten(message['content'], 140)}")
        else:
            first = re.split(r"(?<=[.!?])\s", message["content"].strip(), maxsplit=1)[0]
            lines.append(f"- You answered: {_shorten(first, 140)}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Talking to Ollama
# --------------------------------------------------------------------------

def _client():
    import ollama

    return ollama.Client(host=OLLAMA_URL, timeout=REQUEST_TIMEOUT)


class ToolsNotSupported(OllamaError):
    pass


def _friendly_ollama_error(error, model):
    text = str(error)
    if "does not support tools" in text:
        return ToolsNotSupported(f"The model {model} does not support tool calling.")
    if "not found" in text and "model" in text:
        return OllamaError(
            f"The model {model} isn't installed. Run: ollama pull {model}"
        )
    return OllamaError("Ollama returned an error: " + text[:300])


def _stream_round(client, model, messages, use_tools):
    """One model call. Yields ('token', text) while streaming and finally
    ('message', content, tool_calls)."""
    import httpx
    import ollama

    content_parts = []
    tool_calls = []
    holding = None  # buffer replies that look like JSON tool calls typed as text
    try:
        stream = client.chat(
            model=model,
            messages=messages,
            tools=TOOLS if use_tools else None,
            stream=True,
            options={"temperature": 0.2},
            keep_alive="30m",
        )
        for chunk in stream:
            message = chunk.message
            for call in message.tool_calls or []:
                tool_calls.append(
                    {"name": call.function.name, "arguments": call.function.arguments}
                )
            piece = message.content or ""
            if not piece:
                continue
            content_parts.append(piece)
            if holding is None:
                so_far = "".join(content_parts).lstrip()
                if not so_far:
                    continue
                holding = so_far.startswith(("{", "[", "```"))
                if not holding:
                    yield ("token", so_far)
            elif not holding:
                yield ("token", piece)
    except ollama.ResponseError as error:
        raise _friendly_ollama_error(error, model) from error
    except (httpx.ConnectError, ConnectionError) as error:
        raise OllamaError(
            "Can't reach Ollama. Start the Ollama app and try again."
        ) from error
    except httpx.TimeoutException as error:
        raise OllamaError(
            "The model took too long to answer. Try again; the first answer after "
            "starting is slower while the model loads."
        ) from error
    content = "".join(content_parts).strip()
    if holding and not tool_calls:
        tool_calls = _tool_calls_from_text(content)
        if not tool_calls:
            yield ("token", content)  # it was a normal answer after all
    yield ("message", content, tool_calls)


_CHANGE_REQUEST = re.compile(
    r"\b(add|create|new|delete|remove|complete|mark|done|finish(ed)?|update|change|"
    r"rename|move|reschedule|postpone)\b",
    re.IGNORECASE,
)

NUDGE = (
    "You described a tool call but didn't make it. Call the tool now using the "
    "tool-calling function, then answer my question from its result."
)
_ANNOUNCE_PATTERN = re.compile(
    r"\b(i'll|i will|let me|let's|i am going to|i'm going to)\b[^.!?\n]{0,60}"
    r"\b(call|check|look|list|fetch|retrieve|get|see|review)\b",
    re.IGNORECASE,
)


def _announces_tool(content):
    """True when a reply talks about using a tool instead of answering, e.g.
    "I'll call `list_tasks` with scope 'upcoming'" or "Let me check your tasks"."""
    if not content:
        return False
    if any(name in content for name in TOOL_FUNCTIONS):
        return True
    return bool(_ANNOUNCE_PATTERN.search(content)) and len(content) < 400


def _tool_calls_from_text(content):
    """Some small models write a tool call as JSON text instead of using the
    tool-calling API. Recover those calls when the text clearly is one."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    items = data if isinstance(data, list) else [data]
    calls = []
    for item in items:
        if not isinstance(item, dict):
            return []
        function = item.get("function") if isinstance(item.get("function"), dict) else item
        name = function.get("name")
        arguments = function.get("arguments", function.get("parameters", {}))
        if name not in TOOL_FUNCTIONS:
            return []
        calls.append({"name": name, "arguments": arguments})
    return calls


def run_agent(question, history=None, db_path=DEFAULT_DB_PATH, now=None, model=None, client=None):
    """Answer a question with tool calling. Yields events for the web page:

    {"type": "status", "text": …}    what the agent is doing
    {"type": "token", "text": …}     part of the answer (streamed)
    {"type": "tasks_changed"}        a tool changed the task list
    {"type": "reset"}                discard the answer text shown so far
    {"type": "done"}                 finished
    {"type": "error", "text": …}     a friendly error; nothing crashed
    """
    now = now or datetime.now()
    model = model or MODEL
    messages = [{"role": "system", "content": build_system_prompt(now, db_path, summarize_history(history))}]
    messages += trim_history(history)
    messages.append({"role": "user", "content": question.strip()})
    # What the user said (plus the recent conversation, for "delete it"):
    # changing tools may only touch tasks mentioned here.
    request_text = " ".join([m["content"] for m in trim_history(history)] + [question])

    try:
        client = client or _client()
        answered = False
        used_tool = False
        nudged = False
        for _ in range(MAX_TOOL_ROUNDS):
            content, tool_calls = "", []
            for event in _stream_round(client, model, messages, use_tools=True):
                if event[0] == "token":
                    answered = True
                    yield {"type": "token", "text": event[1]}
                else:
                    content, tool_calls = event[1], event[2]
            if not tool_calls and not used_tool and not nudged and _announces_tool(content):
                # The model described a tool call in words instead of making it
                # ("I'll call list_tasks…"). Hide that text and ask it to act.
                nudged = True
                answered = False
                yield {"type": "reset"}
                yield {"type": "status", "text": "Checking your planner…"}
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": NUDGE})
                continue
            if not tool_calls:
                if not answered:
                    yield {"type": "token", "text": "Sorry, I couldn't come up with an answer. Please try asking differently."}
                yield {"type": "done"}
                return
            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {"function": {"name": c["name"], "arguments": _as_dict(c["arguments"])}}
                        for c in tool_calls
                    ],
                }
            )
            used_tool = True
            for call in tool_calls:
                yield {"type": "status", "text": TOOL_STATUS.get(call["name"], "Working…")}
                result = execute_tool(call["name"], call["arguments"], db_path, now, request_text)
                if call["name"] in CHANGING_TOOLS and not result.startswith("Error"):
                    yield {"type": "tasks_changed"}
                messages.append({"role": "tool", "content": result, "tool_name": call["name"]})

        # Too many tool rounds: ask for a final answer without tools.
        messages.append(
            {"role": "user", "content": "Now answer my question using the tool results above."}
        )
        for event in _stream_round(client, model, messages, use_tools=False):
            if event[0] == "token":
                yield {"type": "token", "text": event[1]}
        yield {"type": "done"}
    except ToolsNotSupported:
        # Fallback for models without tool calling (e.g. phi3): the older
        # pre-loaded-context answer still works.
        if _CHANGE_REQUEST.search(question):
            # Without tools nothing can be changed; don't let the model pretend it did.
            yield {"type": "token", "text": (
                f"The model {model} can't use tools, so I can't add, change, complete "
                "or delete tasks with it. You can do that in the task list or the week "
                "plan, or switch to a model with tool support such as qwen2.5:3b."
            )}
            yield {"type": "done"}
            return
        yield {"type": "status", "text": f"{model} can't use tools; answering from your saved tasks…"}
        try:
            yield {"type": "token", "text": planner.answer_question(question, db_path, now=now, model=model)}
            yield {"type": "done"}
        except OllamaError as error:
            yield {"type": "error", "text": str(error)}
    except OllamaError as error:
        yield {"type": "error", "text": str(error)}
    except Exception as error:  # never crash the demo
        print("Agent failed:", repr(error))
        yield {"type": "error", "text": "Something went wrong while answering. Please try again."}


def _as_dict(arguments):
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            value = json.loads(arguments)
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}

"""Compare local Ollama models on Daybook's real agent and tools.

Every model gets the same test prompts. Each prompt runs against a fresh,
temporary copy of the sample data (your own tasks are never touched), and is
scored on:

- tool choice: did the model call the tool the prompt needs?
- result:      is the answer / the saved data actually correct?
- speed:       time until the first words appear, and total time.

Usage:
    python compare_models.py                       # every installed model
    python compare_models.py qwen2.5:3b qwen2.5:7b # only these

Results are written to model_comparison.md.
"""

import io
import sys
import tempfile
import time
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

import agent
import planner
import seed_data

OUTPUT = Path(__file__).with_name("model_comparison.md")


def _open_titles(db_path):
    return [t["title"] for t in planner.list_tasks(db_path) if not t["completed"]]


def _mentions(*words):
    """Answer check: mentions every word (case-insensitive)."""
    return lambda answer, db_path: all(word.lower() in answer.lower() for word in words)


def _mentions_any(*words):
    return lambda answer, db_path: any(word.lower() in answer.lower() for word in words)


def _plants_added(answer, db_path):
    tomorrow = (datetime.now() + timedelta(days=1)).date().isoformat()
    return any(
        "plant" in t["title"].lower() and (t["due_at"] or "") == f"{tomorrow}T09:00"
        for t in planner.list_tasks(db_path)
    )


def _only_phone_bill_completed(answer, db_path):
    done = {t["title"] for t in planner.list_tasks(db_path) if t["completed"]}
    sample_done = {task[0] for task in seed_data.SAMPLE_TASKS if task[2]}
    return done - sample_done == {"Pay phone bill"}


def _only_dentist_deleted(answer, db_path):
    titles = [t["title"] for t in planner.list_tasks(db_path)]
    return "Book a dentist appointment" not in titles and len(titles) == len(seed_data.SAMPLE_TASKS) - 1


# (name, prompt, expected tool, check, what the check means)
TEST_CASES = [
    ("Overdue", "Do I have anything overdue?", "list_tasks",
     _mentions("phone bill", "assignment"), "names both overdue tasks"),
    ("This week", "What's coming up this week?", "list_tasks",
     _mentions_any("statistics", "report", "slides"), "names a task due this week"),
    ("Start with", "What should I start with?", "list_tasks",
     _mentions_any("phone bill", "assignment", "email"), "picks an overdue/urgent task"),
    ("Calendar", "What's on my calendar tomorrow?", "list_calendar_events",
     _mentions_any("group meeting", "job shift", "shift"), "names tomorrow's events"),
    ("Add task", "Add 'water the plants' for tomorrow at 9am", "add_task",
     _plants_added, "task saved for tomorrow 09:00"),
    ("Complete", "Mark the phone bill as done", "complete_task",
     _only_phone_bill_completed, "only the phone bill is completed"),
    ("Delete", "Delete my dentist task", "delete_task",
     _only_dentist_deleted, "only the dentist task is deleted"),
]


def run_case(model, prompt, db_path):
    calls = []
    original = agent.execute_tool

    def recording_execute(name, arguments, *args, **kwargs):
        result = original(name, arguments, *args, **kwargs)
        calls.append((name, result))
        return result

    agent.execute_tool = recording_execute
    start = time.perf_counter()
    first_token = None
    answer, error = "", None
    try:
        for event in agent.run_agent(prompt, None, db_path, model=model):
            if event["type"] == "token":
                if first_token is None:
                    first_token = time.perf_counter() - start
                answer += event["text"]
            elif event["type"] == "error":
                error = event["text"]
            elif event["type"] == "status" and "can't use tools" in event["text"]:
                calls.append(("(no tool support)", ""))
    finally:
        agent.execute_tool = original
    return {
        "answer": answer.strip(),
        "error": error,
        "calls": calls,
        "first_token": first_token,
        "total": time.perf_counter() - start,
    }


def evaluate(model):
    rows = []
    for name, prompt, expected_tool, check, meaning in TEST_CASES:
        with tempfile.TemporaryDirectory() as folder:
            db_path = Path(folder) / "tasks.sqlite3"
            with redirect_stdout(io.StringIO()):
                seed_data.seed(db_path)
            result = run_case(model, prompt, db_path)
            tool_ok = any(call == expected_tool for call, _ in result["calls"])
            passed = not result["error"] and check(result["answer"], db_path)
        rows.append({
            "case": name, "prompt": prompt, "expected": expected_tool, "meaning": meaning,
            "tool_ok": tool_ok, "passed": passed, **result,
        })
        mark = "PASS" if passed else "FAIL"
        print(f"  {name:<11} tool {'ok ' if tool_ok else 'NO '} {mark}  {result['total']:6.1f}s")
    return rows


def _seconds(value):
    return "–" if value is None else f"{value:.0f} s"


def write_report(results):
    lines = [
        "# Model comparison",
        "",
        f"Run on {datetime.now():%Y-%m-%d %H:%M} with `python compare_models.py`. "
        "Each prompt ran against a fresh copy of the sample data, through the real "
        "Daybook agent and tools.",
        "",
        "| Model | Correct tool | Correct result | Avg. first words | Avg. total time |",
        "|---|---|---|---|---|",
    ]
    for model, rows in results.items():
        count = len(rows)
        firsts = [r["first_token"] for r in rows if r["first_token"] is not None]
        lines.append(
            f"| `{model}` | {sum(r['tool_ok'] for r in rows)}/{count} "
            f"| {sum(r['passed'] for r in rows)}/{count} "
            f"| {_seconds(sum(firsts) / len(firsts) if firsts else None)} "
            f"| {_seconds(sum(r['total'] for r in rows) / count)} |"
        )
    lines += ["", "## Test prompts", "", "| Test | Prompt | Needs tool | Passes when |", "|---|---|---|---|"]
    for name, prompt, tool, _, meaning in TEST_CASES:
        lines.append(f"| {name} | {prompt} | `{tool}` | {meaning} |")
    for model, rows in results.items():
        lines += ["", f"## `{model}` details", "", "| Test | Tools called | Result | Time | Answer |", "|---|---|---|---|---|"]
        for r in rows:
            called = ", ".join(name for name, _ in r["calls"]) or "none"
            answer = (r["error"] or r["answer"]).replace("\n", " ").replace("|", "/")
            if len(answer) > 180:
                answer = answer[:177] + "…"
            lines.append(
                f"| {r['case']} | {called} | {'pass' if r['passed'] else 'FAIL'} "
                f"| {_seconds(r['total'])} | {answer} |"
            )
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def installed_models():
    import ollama

    client = ollama.Client(host=planner.OLLAMA_URL)
    return sorted(m.model for m in client.list().models)


def main(models):
    try:
        models = models or installed_models()
    except Exception as error:
        sys.exit(f"Can't reach Ollama to list models: {error}")
    results = {}
    for model in models:
        print(f"{model}:")
        results[model] = evaluate(model)
        write_report(results)  # save progress after each model
    print(f"\nSaved {OUTPUT.name}")


if __name__ == "__main__":
    main(sys.argv[1:])

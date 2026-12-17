import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from agent import run_agent
from scheduler import build_week_plan
import memory
import notifications
import priority
from planner import (
    DEFAULT_DB_PATH,
    MODEL,
    OllamaError,
    check_ollama,
    add_local_event,
    create_task,
    delete_local_event,
    delete_task,
    get_task,
    update_local_event,
    update_task,
    list_tasks,
    set_task_completed,
    set_task_details,
)
from calendar_integrations import (
    CalendarIntegrationError,
    configure_canvas,
    configure_ics,
    configure_outlook,
    connection_status,
    disconnect_calendar,
    outlook_login_status,
    start_outlook_login,
    sync_calendars,
)


STATIC_DIR = Path(__file__).with_name("static")
MAX_BODY_SIZE = 65_536
CALENDAR_SYNC_INTERVAL = 5 * 60
_last_calendar_sync = 0.0
_calendar_sync_lock = threading.Lock()


def _sync_calendars_if_stale(db_path):
    """Refresh calendars before answering, but at most every 5 minutes, so a
    question doesn't wait on Canvas/Outlook each time. Never blocks the answer
    on a calendar error."""
    global _last_calendar_sync
    with _calendar_sync_lock:
        if time.monotonic() - _last_calendar_sync < CALENDAR_SYNC_INTERVAL:
            return
        _last_calendar_sync = time.monotonic()
    try:
        sync_calendars(db_path)
    except CalendarIntegrationError as error:
        print("Calendar sync before chat failed:", error)


def _memory_payload(db_path):
    return {"profile": memory.get_profile(db_path), "facts": memory.list_facts(db_path),
            "defaults": memory.DEFAULT_PROFILE}


def _tasks_payload(db_path):
    """All tasks with their priority, plus the open task to start with."""
    tasks = [priority.with_priority(task) for task in list_tasks(db_path)]
    best = priority.recommend(tasks)
    return {"tasks": tasks, "recommended_id": best["id"] if best else None}


class PlannerHandler(BaseHTTPRequestHandler):
    db_path = DEFAULT_DB_PATH

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ValueError("Invalid request body size.") from error
        if length < 0 or length > MAX_BODY_SIZE:
            raise ValueError("Request body is too large.")
        try:
            value = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("Send a valid JSON request.") from error
        if not isinstance(value, dict):
            raise ValueError("Send a JSON object.")
        return value

    def _stream_events(self, events):
        """Send agent events as newline-delimited JSON while they happen."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            for event in events:
                self.wfile.write((json.dumps(event) + "\n").encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # the page was closed mid-answer

    def _local_origin(self):
        if self.headers.get("Host") != "127.0.0.1:8000":
            self._send_json({"error": "Requests must use the local app address."}, 403)
            return False
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):
            self._send_json({"error": "Requests must come from this local app."}, 403)
            return False
        return True

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            page = (STATIC_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(page)
        elif path == "/api/tasks":
            self._send_json(_tasks_payload(self.db_path))
        elif path == "/api/notifications":
            query = parse_qs(urlparse(self.path).query)
            try:
                after = int(query.get("after", ["0"])[0])
            except ValueError:
                after = 0
            self._send_json({"notifications": notifications.recent_notifications(self.db_path, after)})
        elif path == "/api/memory":
            self._send_json(_memory_payload(self.db_path))
        elif path == "/api/plan":
            self._send_json(build_week_plan(self.db_path))
        elif path == "/api/health":
            self._send_json(check_ollama())
        elif path == "/api/calendars/status":
            try:
                self._send_json({"providers": connection_status(self.db_path)})
            except CalendarIntegrationError as error:
                self._send_json({"error": str(error)}, 500)
        elif path == "/api/calendars":
            try:
                self._send_json(sync_calendars(self.db_path))
            except CalendarIntegrationError as error:
                self._send_json({"error": str(error)}, 502)
        elif path.startswith("/api/calendars/outlook/status/"):
            flow_id = path.rsplit("/", 1)[-1]
            self._send_json(outlook_login_status(flow_id))
        else:
            self._send_json({"error": "Not found."}, 404)

    def do_POST(self):
        if not self._local_origin():
            return
        path = urlparse(self.path).path
        try:
            data = self._read_json()
            if path == "/api/tasks":
                task = create_task(
                    data.get("title", ""),
                    data.get("due_at"),
                    self.db_path,
                    estimated_minutes=data.get("estimated_minutes"),
                    description=data.get("description"),
                )
                if task and data.get("planned_at"):
                    task = update_task(task["id"], planned_at=data["planned_at"], db_path=self.db_path)
                if task and (data.get("importance") or data.get("priority")):
                    task = set_task_details(
                        task["id"],
                        importance=data.get("importance"),
                        priority_override=data.get("priority"),
                        db_path=self.db_path,
                    )
                if task and priority.needs_estimate(task) and priority.queue_estimate(task["id"]):
                    task = get_task(task["id"], self.db_path)
                self._send_json({"task": priority.with_priority(task)}, 201)
            elif path == "/api/tasks/estimate-missing":
                queued = [
                    task["id"]
                    for task in list_tasks(self.db_path)
                    if priority.needs_estimate(task) and priority.queue_estimate(task["id"])
                ]
                self._send_json({"queued": queued}, 202)
            elif re.fullmatch(r"/api/tasks/\d+/estimate", path):
                task_id = int(path.split("/")[3])
                if get_task(task_id, self.db_path) is None:
                    self._send_json({"error": "Task not found."}, 404)
                elif not priority.queue_estimate(task_id, overwrite=True):
                    self._send_json({"error": "This task is already being estimated."}, 409)
                else:
                    self._send_json({"task": priority.with_priority(get_task(task_id, self.db_path))}, 202)
            elif path == "/api/memory/facts":
                fact = memory.add_fact(data.get("text"), "user", self.db_path)
                self._send_json({"fact": fact, **_memory_payload(self.db_path)}, 201)
            elif path == "/api/memory/reset":
                memory.reset_profile(self.db_path)
                self._send_json(_memory_payload(self.db_path))
            elif path == "/api/notifications/test":
                self._send_json(notifications.send_test())
            elif path == "/api/events":
                event_id = add_local_event(
                    data.get("title"), data.get("start_at"), data.get("end_at"), self.db_path
                )
                self._send_json({"id": event_id}, 201)
            elif path == "/api/chat":
                question = data.get("question", "")
                if not isinstance(question, str) or not question.strip():
                    raise ValueError("Enter a question for the assistant.")
                if len(question) > 1000:
                    raise ValueError("Questions must be 1,000 characters or fewer.")
                history = data.get("history")
                if not isinstance(history, list):
                    history = []
                _sync_calendars_if_stale(self.db_path)
                self._stream_events(run_agent(question, history, self.db_path))
            elif path == "/api/calendars/canvas":
                result = configure_canvas(data.get("token"), self.db_path)
                self._send_json({"provider": result})
            elif path == "/api/calendars/ics":
                result = configure_ics(data.get("url"), self.db_path)
                self._send_json({"provider": result})
            elif path == "/api/calendars/outlook/configure":
                result = configure_outlook(data.get("client_id"), self.db_path)
                self._send_json({"provider": result})
            elif path == "/api/calendars/outlook/start":
                self._send_json(start_outlook_login(self.db_path))
            else:
                self._send_json({"error": "Not found."}, 404)
        except ValueError as error:
            self._send_json({"error": str(error)}, 400)
        except OllamaError as error:
            self._send_json({"error": str(error)}, 502)
        except CalendarIntegrationError as error:
            self._send_json({"error": str(error)}, 502)

    def do_PATCH(self):
        if not self._local_origin():
            return
        if urlparse(self.path).path == "/api/memory":
            try:
                memory.update_profile(self._read_json(), self.db_path)
                self._send_json(_memory_payload(self.db_path))
            except ValueError as error:
                self._send_json({"error": str(error)}, 400)
            return
        event_id = self._event_id_from_path()
        if event_id is not None:
            try:
                data = self._read_json()
                if update_local_event(
                    event_id, data.get("title"), data.get("start_at"), data.get("end_at"), self.db_path
                ):
                    self._send_json({"updated": True})
                else:
                    self._send_json(
                        {"error": "This event comes from a synced calendar and can't be edited here."}, 404
                    )
            except ValueError as error:
                self._send_json({"error": str(error)}, 400)
            return
        task_id = self._task_id_from_path()
        if task_id is None:
            return
        try:
            data = self._read_json()
            editable = ("completed", "estimated_minutes", "title", "due_at", "planned_at")
            details = ("description", "importance", "priority")
            if not any(key in data for key in editable + details):
                raise ValueError("Nothing to change.")
            task = get_task(task_id, self.db_path)
            if task is not None and any(key in data for key in editable[1:]):
                due_at = data.get("due_at")
                planned_at = data.get("planned_at")
                task = update_task(
                    task_id,
                    title=data.get("title"),
                    due_at=due_at or None,
                    clear_deadline="due_at" in data and not due_at,
                    estimated_minutes=data.get("estimated_minutes"),
                    planned_at=planned_at or None,
                    clear_plan="planned_at" in data and not planned_at,
                    db_path=self.db_path,
                )
            if task is not None and any(key in data for key in details):
                task = set_task_details(
                    task_id,
                    description=data.get("description"),
                    # "" clears importance / priority back to automatic.
                    importance=(data["importance"] or "") if "importance" in data else None,
                    priority_override=(data.get("priority") or "") if "priority" in data else None,
                    db_path=self.db_path,
                )
            if task is not None and "completed" in data:
                completed = data.get("completed")
                if not isinstance(completed, bool):
                    raise ValueError("Choose whether the task is complete.")
                task = set_task_completed(task_id, completed, self.db_path)
            if task is None:
                self._send_json({"error": "Task not found."}, 404)
            else:
                self._send_json({"task": priority.with_priority(task)})
        except ValueError as error:
            self._send_json({"error": str(error)}, 400)

    def do_DELETE(self):
        if not self._local_origin():
            return
        path = urlparse(self.path).path
        fact_match = re.fullmatch(r"/api/memory/facts/(\d{1,9})", path)
        if fact_match:
            if memory.delete_fact(int(fact_match.group(1)), self.db_path):
                self._send_json(_memory_payload(self.db_path))
            else:
                self._send_json({"error": "That memory was already deleted."}, 404)
            return
        event_id = self._event_id_from_path()
        if event_id is not None:
            if delete_local_event(event_id, self.db_path):
                self._send_json({"deleted": True})
            else:
                self._send_json(
                    {"error": "This event comes from a synced calendar and can't be deleted here."}, 404
                )
            return
        if path in ("/api/calendars/canvas", "/api/calendars/outlook", "/api/calendars/ics"):
            provider = path.rsplit("/", 1)[-1]
            try:
                self._send_json(
                    {"providers": disconnect_calendar(provider, self.db_path)}
                )
            except CalendarIntegrationError as error:
                self._send_json({"error": str(error)}, 500)
            return
        task_id = self._task_id_from_path()
        if task_id is None:
            return
        if delete_task(task_id, self.db_path):
            self._send_json({"deleted": True})
        else:
            self._send_json({"error": "Task not found."}, 404)

    def _event_id_from_path(self):
        """The event ID from /api/events/<id>, or None for other paths."""
        parts = urlparse(self.path).path.strip("/").split("/")
        if len(parts) == 3 and parts[:2] == ["api", "events"] and re.fullmatch(r"[\w-]{1,80}", parts[2]):
            return parts[2]
        return None

    def _task_id_from_path(self):
        parts = urlparse(self.path).path.strip("/").split("/")
        if len(parts) != 3 or parts[:2] != ["api", "tasks"]:
            self._send_json({"error": "Not found."}, 404)
            return None
        try:
            task_id = int(parts[2])
            if task_id < 1:
                raise ValueError
        except ValueError:
            self._send_json({"error": "Invalid task ID."}, 400)
            return None
        return task_id

    def log_message(self, format_string, *args):
        print("%s - %s" % (self.address_string(), format_string % args))


DEMO_DB_PATH = DEFAULT_DB_PATH.parent / "demo" / "tasks.sqlite3"


class DaybookServer(ThreadingHTTPServer):
    # Python's default (SO_REUSEADDR) lets a second copy on Windows share port
    # 8000 with one that is already running: requests then reach either copy.
    # Refuse instead, so only one Daybook runs at a time.
    allow_reuse_address = False

    def server_bind(self):
        import socket

        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def reset_demo_database(db_path=DEMO_DB_PATH):
    """A fresh copy of the sample data, so every demo starts the same way.
    It lives in its own folder: no calendar credentials there, so your own
    calendars (and your own tasks) never show up in a demo."""
    import seed_data

    db_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(f"{db_path}{suffix}").unlink(missing_ok=True)
    seed_data.seed(db_path)
    return db_path


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Run Daybook at http://127.0.0.1:8000")
    parser.add_argument(
        "--demo", action="store_true",
        help="use a separate demo database, reset with sample data on every start",
    )
    args = parser.parse_args(argv)
    # Claim the port first: if Daybook is already running, stop here before
    # touching any data (a second demo start used to reset the running demo).
    try:
        server = DaybookServer(("127.0.0.1", 8000), PlannerHandler)
    except OSError:
        print("Port 8000 is already in use: Daybook (or another program) is already running.")
        print("Close the other window (Ctrl+C there) and start Daybook again.")
        raise SystemExit(1)
    if args.demo:
        PlannerHandler.db_path = reset_demo_database()
        print("DEMO MODE: fresh sample data in data/demo (your own tasks and calendars are not used).")
    else:
        PlannerHandler.db_path = DEFAULT_DB_PATH
    reminders = notifications.ReminderThread(PlannerHandler.db_path)
    reminders.start()  # deadline reminders: checks every minute in the background
    priority.start_worker(PlannerHandler.db_path)  # AI effort estimates, one at a time
    print(f"Daily Planner is running at http://127.0.0.1:8000 (Ollama model: {MODEL})")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Daily Planner.")
    finally:
        reminders.stop()
        server.server_close()


if __name__ == "__main__":
    main()

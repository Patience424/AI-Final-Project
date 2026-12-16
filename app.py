import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from agent import run_agent
from scheduler import build_week_plan
from planner import (
    DEFAULT_DB_PATH,
    MODEL,
    OllamaError,
    check_ollama,
    create_task,
    delete_task,
    get_task,
    update_task,
    list_tasks,
    set_task_completed,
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
            self._send_json({"tasks": list_tasks(self.db_path)})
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
                )
                self._send_json({"task": task}, 201)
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
        task_id = self._task_id_from_path()
        if task_id is None:
            return
        try:
            data = self._read_json()
            if "completed" not in data and "estimated_minutes" not in data:
                raise ValueError("Nothing to change.")
            task = get_task(task_id, self.db_path)
            if task is not None and "estimated_minutes" in data:
                task = update_task(
                    task_id,
                    estimated_minutes=data["estimated_minutes"],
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
                self._send_json({"task": task})
        except ValueError as error:
            self._send_json({"error": str(error)}, 400)

    def do_DELETE(self):
        if not self._local_origin():
            return
        path = urlparse(self.path).path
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


def main():
    PlannerHandler.db_path = DEFAULT_DB_PATH
    server = ThreadingHTTPServer(("127.0.0.1", 8000), PlannerHandler)
    print(f"Daily Planner is running at http://127.0.0.1:8000 (Ollama model: {MODEL})")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Daily Planner.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import agent
import planner
import priority
import scheduler

NOW = datetime(2026, 12, 16, 10, 0)  # Wednesday


def _task(**fields):
    base = {"id": 1, "title": "Task", "due_at": None, "completed": False,
            "estimated_minutes": None, "importance": None, "priority_override": None}
    base.update(fields)
    return base


class EstimateClient:
    """Fake Ollama client returning one JSON reply per call (or raising)."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(message=SimpleNamespace(content=reply))


class PriorityScoreTests(unittest.TestCase):
    def test_overdue_important_task_is_high(self):
        info = priority.priority_for(
            _task(due_at=(NOW - timedelta(days=1)).isoformat(), importance=4, estimated_minutes=30), NOW
        )
        self.assertEqual(info["level"], "high")
        self.assertEqual(info["score"], 60 + 22 + 10)
        self.assertIn("overdue +60", info["reasons"])

    def test_no_deadline_optional_long_task_is_low(self):
        info = priority.priority_for(_task(importance=1, estimated_minutes=300), NOW)
        self.assertEqual((info["level"], info["score"]), ("low", 5))

    def test_slack_counts_the_time_the_task_takes(self):
        # Due in 30 hours but takes 10 hours: only 20 hours of slack -> "within a day".
        due = (NOW + timedelta(hours=30)).isoformat()
        long_task = priority.priority_for(_task(due_at=due, estimated_minutes=600), NOW)
        short_task = priority.priority_for(_task(due_at=due, estimated_minutes=60), NOW)
        self.assertIn("due within a day +50", long_task["reasons"])
        self.assertIn("due within 2 days +40", short_task["reasons"])

    def test_not_enough_time_left_is_maximum_urgency(self):
        due = (NOW + timedelta(hours=2)).isoformat()
        info = priority.priority_for(_task(due_at=due, estimated_minutes=240), NOW)
        self.assertEqual(info["reasons"][0], "not enough time left before the deadline +60")

    def test_unknown_values_are_marked_as_assumed(self):
        info = priority.priority_for(_task(), NOW)
        self.assertIn("importance not set yet, assumed normal +15", info["reasons"])
        self.assertFalse(any("quick win" in reason for reason in info["reasons"]))

    def test_user_override_wins_but_shows_the_score(self):
        info = priority.priority_for(_task(priority_override="high", importance=1), NOW)
        self.assertEqual(info["level"], "high")
        self.assertTrue(info["overridden"])
        self.assertTrue(info["reasons"][0].startswith("set to high by you"))

    def test_recommend_picks_highest_priority_open_task(self):
        tasks = [
            _task(id=1, title="Later", due_at=(NOW + timedelta(days=10)).isoformat(), importance=3),
            _task(id=2, title="Overdue bill", due_at=(NOW - timedelta(hours=3)).isoformat(), importance=4),
            _task(id=3, title="Done", due_at=(NOW - timedelta(days=2)).isoformat(), importance=5, completed=True),
        ]
        self.assertEqual(priority.recommend(tasks, NOW)["id"], 2)
        # The user says the bill can wait: a "low" override puts it below a medium task.
        tasks[0]["importance"] = 5  # Later: 10 + 30 = 40 -> medium
        tasks[1]["priority_override"] = "low"
        self.assertEqual(priority.recommend(tasks, NOW)["id"], 1)
        self.assertIsNone(priority.recommend([tasks[2]], NOW))


class ParseEstimateTests(unittest.TestCase):
    def test_valid_json(self):
        result = priority.parse_estimate('{"estimated_minutes": 90, "importance": 4, "reason": "Graded."}')
        self.assertEqual(result, {"estimated_minutes": 90, "importance": 4, "reason": "Graded."})

    def test_values_are_clamped(self):
        result = priority.parse_estimate('{"estimated_minutes": 5000, "importance": 9, "reason": ""}')
        self.assertEqual((result["estimated_minutes"], result["importance"]), (1440, 5))
        self.assertEqual(result["reason"], "No reason given.")

    def test_json_inside_text_is_found(self):
        result = priority.parse_estimate('Sure! {"estimated_minutes": "45", "importance": 2.6, "reason": "x"}')
        self.assertEqual((result["estimated_minutes"], result["importance"]), (45, 3))

    def test_garbage_is_rejected(self):
        for reply in ("no json here", '{"importance": 3}', '{"estimated_minutes": -5, "importance": 3}',
                      '{"estimated_minutes": "lots", "importance": 3}', "[1, 2]"):
            with self.assertRaises(ValueError, msg=reply):
                priority.parse_estimate(reply)

    def test_keyword_guess(self):
        self.assertEqual(priority.guess_estimate("Study for the statistics exam")["estimated_minutes"], 600)
        self.assertEqual(priority.guess_estimate("Pay phone bill")["importance"], 4)
        self.assertEqual(priority.guess_estimate("Something unusual")["estimated_minutes"], 60)


class EstimateTaskTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "tasks.sqlite3"

    def tearDown(self):
        self.tmp.cleanup()

    def test_ai_estimate_is_saved_with_its_source(self):
        task = planner.create_task("Write essay", None, self.db, description="2000 words")
        client = EstimateClient('{"estimated_minutes": 240, "importance": 4, "reason": "Long graded essay."}')
        task = priority.estimate_task(task["id"], self.db, client=client, model="test")
        self.assertEqual((task["estimated_minutes"], task["estimate_source"]), (240, "ai"))
        self.assertEqual((task["importance"], task["importance_source"]), (4, "ai"))
        self.assertEqual(task["ai_reason"], "Long graded essay.")
        self.assertIn("2000 words", client.calls[0]["messages"][0]["content"])
        self.assertEqual(client.calls[0]["format"], priority.ESTIMATE_SCHEMA)

    def test_retries_once_then_falls_back_to_a_guess(self):
        task = planner.create_task("Pay rent", None, self.db)
        client = EstimateClient("not json", ConnectionError("Ollama is down"))
        task = priority.estimate_task(task["id"], self.db, client=client)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual((task["estimated_minutes"], task["estimate_source"]), (20, "guess"))
        self.assertEqual(task["importance_source"], "guess")

    def test_automatic_estimate_never_overwrites_user_values(self):
        task = planner.create_task("Report", None, self.db, estimated_minutes=120)
        planner.set_task_details(task["id"], importance=5, db_path=self.db)
        client = EstimateClient('{"estimated_minutes": 30, "importance": 2, "reason": "Short."}')
        task = priority.estimate_task(task["id"], self.db, client=client)
        self.assertEqual((task["estimated_minutes"], task["estimate_source"]), (120, "user"))
        self.assertEqual((task["importance"], task["importance_source"]), (5, "user"))
        self.assertEqual(task["ai_reason"], "Short.")

    def test_requested_estimate_overwrites(self):
        task = planner.create_task("Report", None, self.db, estimated_minutes=120)
        client = EstimateClient('{"estimated_minutes": 30, "importance": 2, "reason": "Short."}')
        task = priority.estimate_task(task["id"], self.db, overwrite=True, client=client)
        self.assertEqual((task["estimated_minutes"], task["estimate_source"]), (30, "ai"))

    def test_deleted_task_returns_none(self):
        self.assertIsNone(priority.estimate_task(99, self.db, client=EstimateClient()))

    def test_user_edits_mark_the_source(self):
        task = planner.create_task("Report", None, self.db)
        self.assertIsNone(task["estimate_source"])
        task = planner.update_task(task["id"], estimated_minutes=45, db_path=self.db)
        self.assertEqual(task["estimate_source"], "user")
        task = planner.set_task_details(task["id"], importance="", priority_override="low", db_path=self.db)
        self.assertIsNone(task["importance"])
        self.assertEqual(task["priority_override"], "low")
        task = planner.set_task_details(task["id"], priority_override="auto", db_path=self.db)
        self.assertIsNone(task["priority_override"])

    def test_invalid_details_are_rejected(self):
        task = planner.create_task("Report", None, self.db)
        for kwargs in ({"importance": 7}, {"importance": "very"}, {"priority_override": "urgent"},
                       {"description": "x" * 2001}):
            with self.assertRaises(ValueError, msg=kwargs):
                planner.set_task_details(task["id"], db_path=self.db, **kwargs)

    def test_worker_estimates_in_the_background(self):
        task = planner.create_task("Email the teacher", None, self.db)
        worker = priority.EstimateWorker(self.db)
        reply = {"estimated_minutes": 15, "importance": 3, "reason": "Quick email."}
        with mock.patch.object(priority, "ask_model", return_value=reply):
            self.assertTrue(worker.submit(task["id"]))
            self.assertFalse(worker.submit(task["id"]))  # already queued
            self.assertEqual(planner.get_task(task["id"], self.db)["estimate_status"], "pending")
            worker.start()
            for _ in range(200):
                if planner.get_task(task["id"], self.db)["estimate_status"] is None:
                    break
                time.sleep(0.02)
        task = planner.get_task(task["id"], self.db)
        self.assertEqual((task["estimated_minutes"], task["estimate_status"]), (15, None))

    def test_needs_estimate(self):
        self.assertTrue(priority.needs_estimate({"completed": False, "estimate_source": "sample", "importance_source": "ai"}))
        self.assertFalse(priority.needs_estimate({"completed": False, "estimate_source": "user", "importance_source": "ai"}))
        self.assertFalse(priority.needs_estimate({"completed": True, "estimate_source": None, "importance_source": None}))


class AgentAndPlanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "tasks.sqlite3"

    def tearDown(self):
        self.tmp.cleanup()

    def test_list_tasks_is_sorted_by_priority_with_reasons(self):
        planner.create_task("Tidy desk", None, self.db, estimated_minutes=30)
        bill = planner.create_task("Pay phone bill", "2026-12-15T12:00", self.db, estimated_minutes=15)
        planner.set_task_details(bill["id"], importance=4, db_path=self.db)
        result = agent.execute_tool("list_tasks", {"scope": "all"}, self.db, NOW)
        lines = result.splitlines()
        self.assertIn("Pay phone bill", lines[1])
        self.assertIn("priority high", lines[1])
        self.assertIn("overdue +60", lines[1])
        self.assertIn("recommend the FIRST task listed", lines[0])

    def test_estimate_tool_uses_the_confirmation_guard(self):
        task = planner.create_task("Write essay", None, self.db)
        reply = {"estimated_minutes": 180, "importance": 4, "reason": "Graded essay."}
        with mock.patch.object(priority, "ask_model", return_value=reply):
            wrong = agent.execute_tool(
                "estimate_task", {"task_id": task["id"], "task_title": "Something else"},
                self.db, NOW, request_text="estimate the essay")
            self.assertTrue(wrong.startswith("Error"))
            result = agent.execute_tool(
                "estimate_task", {"task_id": task["id"], "task_title": "Write essay"},
                self.db, NOW, request_text="estimate the essay")
        self.assertIn("takes about 3 h", result)
        self.assertIn("Graded essay.", result)
        self.assertEqual(planner.get_task(task["id"], self.db)["importance"], 4)

    def test_update_tool_sets_importance_and_priority(self):
        task = planner.create_task("Write essay", None, self.db)
        agent.execute_tool(
            "update_task",
            {"task_id": task["id"], "task_title": "Write essay", "importance": 5, "priority": "high"},
            self.db, NOW, request_text="the essay is critical, make it high priority")
        task = planner.get_task(task["id"], self.db)
        self.assertEqual((task["importance"], task["priority_override"]), (5, "high"))

    def test_add_tool_without_worker_does_not_queue(self):
        result = agent.execute_tool("add_task", {"title": "Call mum"}, self.db, NOW)
        self.assertEqual(result, "Added task #1 Call mum: no deadline")

    def test_plan_orders_no_deadline_tasks_by_priority(self):
        low = planner.create_task("Low thing", None, self.db, estimated_minutes=60)
        high = planner.create_task("Important thing", None, self.db, estimated_minutes=60)
        planner.set_task_details(low["id"], importance=1, db_path=self.db)
        planner.set_task_details(high["id"], importance=5, db_path=self.db)
        plan = scheduler.build_week_plan(self.db, NOW)
        blocks = [block for day in plan["days"] for block in day["blocks"]]
        ordered = sorted(blocks, key=lambda block: block["start_at"])
        self.assertEqual(ordered[0]["title"], "Important thing")
        self.assertEqual(ordered[0]["priority"], "medium")


if __name__ == "__main__":
    unittest.main()

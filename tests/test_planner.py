import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import planner


class TaskStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "tasks.sqlite3"
        planner.initialize_database(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_create_list_complete_and_delete_task(self):
        task = planner.create_task("Write report", "2026-11-28T15:30", self.db_path)
        self.assertEqual(task["title"], "Write report")
        self.assertFalse(task["completed"])

        updated = planner.set_task_completed(task["id"], True, self.db_path)
        self.assertTrue(updated["completed"])
        self.assertEqual(planner.list_tasks(self.db_path), [updated])

        self.assertTrue(planner.delete_task(task["id"], self.db_path))
        self.assertEqual(planner.list_tasks(self.db_path), [])

    def test_task_lookup_scopes_return_expected_open_tasks(self):
        now = datetime(2026, 11, 27, 9, 0)
        overdue = planner.create_task("Overdue", "2026-11-26T09:00", self.db_path)
        today = planner.create_task("Today", "2026-11-27T15:00", self.db_path)
        planner.create_task("Next week", "2026-12-03T09:00", self.db_path)
        planner.create_task("No deadline", None, self.db_path)
        planner.set_task_completed(overdue["id"], True, self.db_path)

        self.assertEqual(
            [task["title"] for task in planner.get_saved_tasks("today", self.db_path, now)],
            ["Today", "No deadline"],
        )
        self.assertEqual(
            [task["title"] for task in planner.get_saved_tasks("upcoming", self.db_path, now)],
            ["Today", "Next week"],
        )
        self.assertEqual(
            [task["title"] for task in planner.get_saved_tasks("overdue", self.db_path, now)],
            [],
        )

    def test_task_title_and_deadline_validation(self):
        with self.assertRaisesRegex(ValueError, "title is required"):
            planner.create_task("   ", db_path=self.db_path)
        with self.assertRaisesRegex(ValueError, "title is required"):
            planner.create_task(42, db_path=self.db_path)
        with self.assertRaisesRegex(ValueError, "valid deadline"):
            planner.create_task("Task", "not-a-date", self.db_path)
        with self.assertRaisesRegex(ValueError, "valid deadline"):
            planner.create_task("Task", 42, self.db_path)

    def test_calendar_events_can_be_synced_and_queried_by_scope(self):
        planner.save_calendar_events(
            "canvas",
            [
                {
                    "id": "assignment-1",
                    "title": "Submit assignment",
                    "start_at": "2026-11-27T14:00:00+00:00",
                    "end_at": None,
                    "location": "Canvas",
                    "web_url": "https://thomasmore.instructure.com/courses/1",
                },
            ],
            self.db_path,
        )
        planner.save_calendar_events(
            "canvas",
            [
                {
                    "id": "assignment-1",
                    "title": "Updated assignment",
                    "start_at": "2026-11-27T14:00:00+00:00",
                    "end_at": None,
                    "location": "Canvas",
                    "web_url": "",
                }
            ],
            self.db_path,
        )
        planner.save_calendar_events(
            "outlook",
            [
                {
                    "id": "lecture-1",
                    "title": "Lecture",
                    "start_at": "2026-12-01T10:00:00+00:00",
                    "end_at": None,
                    "location": "",
                    "web_url": "",
                }
            ],
            self.db_path,
        )
        now = datetime(2026, 11, 27, 9, 0)

        self.assertEqual(
            [event["title"] for event in planner.get_calendar_events("today", self.db_path, now)],
            ["Updated assignment"],
        )
        self.assertEqual(
            [event["title"] for event in planner.get_calendar_events("upcoming", self.db_path, now)],
            ["Updated assignment", "Lecture"],
        )
        self.assertEqual(planner.get_calendar_events("overdue", self.db_path, now), [])


class AssistantTests(unittest.TestCase):
    def test_question_scope_is_used_to_load_saved_tasks(self):
        tasks = [{"id": 1, "title": "Prepare slides", "due_at": None, "completed": False}]
        with patch("planner.get_saved_tasks", return_value=tasks) as lookup:
            with patch("planner.get_calendar_events", return_value=[]):
                with patch("planner._post_ollama", return_value="Start with the slides.") as chat:
                    answer = planner.answer_question("What should I focus on today?")

        self.assertEqual(answer, "Start with the slides.")
        lookup.assert_called_once_with("today", planner.DEFAULT_DB_PATH)
        payload = chat.call_args.args[0]
        self.assertEqual(payload["model"], planner.MODEL)
        self.assertIn("Prepare slides", payload["messages"][0]["content"])

    def test_question_scopes(self):
        self.assertEqual(planner._scope_for_question("What is overdue?"), "overdue")
        self.assertEqual(planner._scope_for_question("What's coming up soon?"), "upcoming")
        self.assertEqual(planner._scope_for_question("Help me choose"), "all")

    def test_empty_task_lookup_returns_a_grounded_answer_without_model_invention(self):
        with patch("planner.get_saved_tasks", return_value=[]) as lookup:
            with patch("planner.get_calendar_events", return_value=[]):
                with patch("planner._post_ollama") as chat:
                    answer = planner.answer_question("What's coming up soon?")

        self.assertEqual(
            answer,
            "There are no tasks or calendar events in the next seven days.",
        )
        lookup.assert_called_once_with("upcoming", planner.DEFAULT_DB_PATH)
        chat.assert_not_called()

    def test_calendar_events_are_included_in_the_assistant_context(self):
        events = [
            {
                "provider": "canvas",
                "id": "assignment-1",
                "title": "Submit assignment",
                "start_at": "2026-11-27T14:00:00+00:00",
                "end_at": None,
                "location": "",
                "web_url": "",
            }
        ]
        with patch("planner.get_saved_tasks", return_value=[]):
            with patch("planner.get_calendar_events", return_value=events):
                with patch("planner._post_ollama", return_value="Submit the assignment today.") as chat:
                    answer = planner.answer_question("What should I focus on today?")

        self.assertEqual(answer, "Submit the assignment today.")
        self.assertIn("Submit assignment", chat.call_args.args[0]["messages"][0]["content"])


class DateLabelTests(unittest.TestCase):
    now = datetime(2026, 12, 11, 14, 30)  # Friday

    def test_deadline_labels(self):
        cases = {
            None: "no deadline",
            "2026-12-10T23:59": "OVERDUE by 1 day (was due yesterday at 23:59)",
            "2026-12-09T12:00": "OVERDUE by 2 days (was due Wed 9 Dec at 12:00)",
            "2026-12-11T09:00": "OVERDUE by 5 hours (was due today at 09:00)",
            "2026-12-11T17:00": "due today at 17:00 (in 2 hours)",
            "2026-12-11T14:50": "due today at 14:50 (in less than an hour)",
            "2026-12-12T10:00": "due tomorrow at 10:00",
            "2026-12-15T10:00": "due in 4 days (Tue 15 Dec at 10:00)",
        }
        for due_at, expected in cases.items():
            with self.subTest(due_at=due_at):
                self.assertEqual(planner.describe_deadline(due_at, self.now), expected)

    def test_event_labels(self):
        def event(start, end=None):
            return {"start_at": start, "end_at": end}

        self.assertEqual(
            planner.describe_event(event("2026-12-11T13:00", "2026-12-11T15:00"), self.now),
            "today 13:00–15:00 (happening now)",
        )
        self.assertEqual(
            planner.describe_event(event("2026-12-11T09:00", "2026-12-11T10:00"), self.now),
            "today 09:00–10:00 (already over)",
        )
        self.assertEqual(
            planner.describe_event(event("2026-12-14T18:00", "2026-12-14T19:00"), self.now),
            "Mon 14 Dec 18:00–19:00",
        )

    def test_prompt_contains_labels_not_raw_timestamps(self):
        tasks = [
            {"id": 1, "title": "Submit assignment", "due_at": "2026-12-10T23:59", "completed": False},
            {"id": 2, "title": "Book dentist", "due_at": None, "completed": False},
        ]
        with patch("planner.get_saved_tasks", return_value=tasks):
            with patch("planner.get_calendar_events", return_value=[]):
                with patch("planner._post_ollama", return_value="ok") as chat:
                    planner.answer_question("What should I start with?", now=self.now)
        prompt = chat.call_args.args[0]["messages"][0]["content"]
        self.assertIn("Friday 11 December 2026, 14:30", prompt)
        self.assertIn("- Submit assignment: OVERDUE by 1 day (was due yesterday at 23:59)", prompt)
        self.assertIn("- Book dentist: no deadline", prompt)
        self.assertNotIn("2026-12-10T23:59", prompt)


if __name__ == "__main__":
    unittest.main()

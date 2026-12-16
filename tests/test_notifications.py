import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import notifications
import planner

NOW = datetime(2026, 12, 16, 10, 0)


class ReminderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db = Path(self.temp_dir.name) / "tasks.sqlite3"
        planner.initialize_database(self.db)

    def collect(self, now):
        return notifications.collect_due_reminders(self.db, now)

    def kinds(self, reminders):
        return [(r["title"], r["kind"]) for r in reminders]

    def test_24h_then_2h_then_overdue_each_exactly_once(self):
        planner.create_task("Report", "2026-12-17T09:00", self.db)
        self.assertEqual(self.collect(datetime(2026, 12, 16, 8, 0)), [])          # 25 h before
        self.assertEqual(self.kinds(self.collect(NOW)), [("Report", "24h")])       # 23 h before
        self.assertEqual(self.collect(NOW), [])                                    # no duplicate
        self.assertEqual(self.kinds(self.collect(datetime(2026, 12, 17, 7, 30))), [("Report", "2h")])
        self.assertEqual(self.collect(datetime(2026, 12, 17, 8, 0)), [])
        overdue = self.collect(datetime(2026, 12, 17, 9, 1))
        self.assertEqual(self.kinds(overdue), [("Report", "overdue")])
        self.assertIn("OVERDUE by less than an hour", overdue[0]["message"])
        self.assertEqual(self.collect(datetime(2026, 12, 18, 9, 0)), [])

    def test_only_the_most_urgent_reminder_when_several_apply(self):
        planner.create_task("Late already", "2026-12-15T12:00", self.db)
        planner.create_task("Due in 1 hour", "2026-12-16T11:00", self.db)
        self.assertEqual(
            sorted(self.kinds(self.collect(NOW))),
            [("Due in 1 hour", "2h"), ("Late already", "overdue")],
        )
        # The skipped, less urgent reminders are not sent later either.
        self.assertEqual(self.collect(NOW), [])

    def test_completed_and_undated_tasks_get_no_reminders(self):
        done = planner.create_task("Done", "2026-12-16T11:00", self.db)
        planner.set_task_completed(done["id"], True, self.db)
        planner.create_task("Someday", None, self.db)
        self.assertEqual(self.collect(NOW), [])

    def test_changing_the_deadline_starts_reminders_fresh(self):
        task = planner.create_task("Essay", "2026-12-16T11:00", self.db)
        self.assertEqual(self.kinds(self.collect(NOW)), [("Essay", "2h")])
        planner.update_task(task["id"], due_at="2026-12-17T09:00", db_path=self.db)
        self.assertEqual(self.kinds(self.collect(NOW)), [("Essay", "24h")])

    def test_page_feed_lists_only_shown_reminders_newest_first(self):
        planner.create_task("A", "2026-12-15T12:00", self.db)
        self.collect(NOW)
        planner.create_task("B", "2026-12-16T11:00", self.db)
        self.collect(NOW)
        feed = notifications.recent_notifications(self.db)
        self.assertEqual([(r["title"], r["heading"]) for r in feed],
                         [("B", "Deadline in under 2 hours"), ("A", "Overdue task")])
        self.assertEqual(notifications.recent_notifications(self.db, after_id=feed[0]["id"]), [])

    def test_many_reminders_become_one_desktop_notification(self):
        for number in range(5):
            planner.create_task(f"Task {number}", "2026-12-15T12:00", self.db)
        with patch("notifications.show_desktop") as show:
            reminders = notifications.check_once(self.db, NOW)
        self.assertEqual(len(reminders), 5)
        show.assert_called_once()
        self.assertIn("5 overdue", show.call_args.args[0])

    def test_few_reminders_are_shown_one_by_one(self):
        planner.create_task("Report", "2026-12-16T11:00", self.db)
        with patch("notifications.show_desktop") as show:
            notifications.check_once(self.db, NOW)
        show.assert_called_once_with(
            "Daybook: Deadline in under 2 hours",
            "“Report”: due today at 11:00 (in 1 hour).",
        )

    def test_desktop_failure_falls_back_to_console(self):
        with patch("plyer.notification.notify", side_effect=NotImplementedError("no backend")):
            with patch("builtins.print") as printed:
                self.assertFalse(notifications.show_desktop("Daybook", "hello"))
        self.assertIn("[Daybook reminder] Daybook: hello", printed.call_args_list[0].args[0])

    def test_background_thread_survives_errors(self):
        calls = []

        def failing_check(db_path):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("database locked")
            thread.stop()

        thread = notifications.ReminderThread(self.db, interval=0.01)
        with patch("notifications.check_once", side_effect=failing_check):
            with patch("builtins.print"):
                thread.start()
                thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()

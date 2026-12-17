import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import memory
import planner
import scheduler

NOW = datetime(2026, 12, 16, 8, 0)  # Wednesday morning, before planning hours


def _utc(local_text):
    return datetime.fromisoformat(local_text).astimezone().astimezone(timezone.utc).isoformat()


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db = Path(self.temp_dir.name) / "tasks.sqlite3"
        planner.initialize_database(self.db)

    def events(self, *items):
        planner.save_calendar_events(
            "demo",
            [
                {"id": f"e{i}", "title": title, "start_at": _utc(start), "end_at": _utc(end),
                 "location": "", "web_url": ""}
                for i, (title, start, end) in enumerate(items)
            ],
            self.db,
        )

    def plan(self, now=NOW, **profile):
        # Plain profile (no breaks, long blocks) unless a test sets its own,
        # so the basic placement rules are tested on their own.
        settings = {**memory.DEFAULT_PROFILE, "focus_minutes": 480, "break_minutes": 0, **profile}
        return scheduler.build_week_plan(self.db, now=now, profile=settings)

    def blocks(self, plan, title):
        return [
            (b["start_at"], b["end_at"])
            for day in plan["days"] for b in day["blocks"] if b["title"] == title
        ]

    def test_task_is_split_around_an_event(self):
        self.events(("Lecture", "2026-12-16T10:00", "2026-12-16T12:00"))
        planner.create_task("Essay", "2026-12-16T18:00", self.db, estimated_minutes=180)
        self.assertEqual(
            self.blocks(self.plan(), "Essay"),
            [("2026-12-16T09:00", "2026-12-16T10:00"), ("2026-12-16T12:00", "2026-12-16T14:00")],
        )

    def test_task_that_cannot_fit_gets_a_warning(self):
        self.events(("Lecture", "2026-12-16T09:00", "2026-12-16T11:00"))
        planner.create_task("Report", "2026-12-16T12:00", self.db, estimated_minutes=120)
        plan = self.plan()
        self.assertEqual(self.blocks(plan, "Report"), [("2026-12-16T11:00", "2026-12-16T12:00")])
        self.assertEqual(len(plan["warnings"]), 1)
        self.assertIn("1 h short", plan["warnings"][0]["message"])

    def test_due_soon_goes_before_overdue_and_no_deadline_goes_last(self):
        planner.create_task("Someday", None, self.db, estimated_minutes=60)
        planner.create_task("Late", "2026-12-15T12:00", self.db, estimated_minutes=60)
        planner.create_task("Tomorrow", "2026-12-17T12:00", self.db, estimated_minutes=60)
        plan = self.plan()
        order = [b["title"] for b in plan["days"][0]["blocks"]]
        self.assertEqual(order, ["Tomorrow", "Late", "Someday"])
        late = plan["days"][0]["blocks"][1]
        self.assertTrue(late["overdue"])

    def test_missing_estimate_is_planned_as_one_hour(self):
        planner.create_task("Unknown size", None, self.db)
        block = self.plan()["days"][0]["blocks"][0]
        self.assertEqual((block["start_at"], block["end_at"]), ("2026-12-16T09:00", "2026-12-16T10:00"))
        self.assertFalse(block["estimated"])

    def test_time_already_passed_today_is_not_used(self):
        planner.create_task("Later today", None, self.db, estimated_minutes=30)
        plan = self.plan(now=datetime(2026, 12, 16, 14, 5))
        self.assertEqual(self.blocks(plan, "Later today"), [("2026-12-16T14:15", "2026-12-16T14:45")])

    def test_all_day_events_do_not_block_time_and_overlaps_count_once(self):
        self.events(
            ("Birthday", "2026-12-16T00:00", "2026-12-17T00:00"),
            ("Shift", "2026-12-16T17:00", "2026-12-16T21:00"),
            ("Gym", "2026-12-16T18:00", "2026-12-16T19:00"),
        )
        planner.create_task("Read", None, self.db, estimated_minutes=60)
        day = self.plan()["days"][0]
        self.assertEqual(day["event_minutes"], 240)
        self.assertEqual(self.blocks(self.plan(), "Read"), [("2026-12-16T09:00", "2026-12-16T10:00")])
        self.assertTrue(next(e for e in day["events"] if e["title"] == "Birthday")["all_day"])

    def test_completed_tasks_are_not_planned(self):
        task = planner.create_task("Done already", None, self.db, estimated_minutes=60)
        planner.set_task_completed(task["id"], True, self.db)
        self.assertEqual(self.blocks(self.plan(), "Done already"), [])

    def test_pinned_task_stays_put_and_others_plan_around_it(self):
        pinned = planner.create_task("Pinned", None, self.db, estimated_minutes=60)
        planner.update_task(pinned["id"], planned_at="2026-12-16T09:00", db_path=self.db)
        planner.create_task("Auto", None, self.db, estimated_minutes=30)
        plan = self.plan()
        self.assertEqual(self.blocks(plan, "Pinned"), [("2026-12-16T09:00", "2026-12-16T10:00")])
        self.assertEqual(self.blocks(plan, "Auto"), [("2026-12-16T10:00", "2026-12-16T10:30")])
        self.assertTrue(plan["days"][0]["blocks"][0]["pinned"])

    def test_quick_overdue_task_goes_first(self):
        planner.create_task("Big report", "2026-12-17T12:00", self.db, estimated_minutes=480)
        planner.create_task("Pay bill", "2026-12-15T12:00", self.db, estimated_minutes=15)
        planner.create_task("Late essay", "2026-12-15T12:00", self.db, estimated_minutes=120)
        order = [b["title"] for b in self.plan()["days"][0]["blocks"]]
        self.assertEqual(order[:2], ["Pay bill", "Big report"])
        self.assertIn("Late essay", order[2:])

    def test_focus_blocks_and_breaks_from_the_profile(self):
        planner.create_task("Report", None, self.db, estimated_minutes=240)
        planner.create_task("Email", None, self.db, estimated_minutes=15)
        plan = self.plan(focus_minutes=90, break_minutes=15)
        # The quick email has the higher priority score, so it goes first.
        self.assertEqual(self.blocks(plan, "Email"), [("2026-12-16T09:00", "2026-12-16T09:15")])
        self.assertEqual(
            self.blocks(plan, "Report"),
            [("2026-12-16T09:30", "2026-12-16T11:00"), ("2026-12-16T11:15", "2026-12-16T12:45"),
             ("2026-12-16T13:00", "2026-12-16T14:00")],
        )

    def test_working_hours_from_the_profile(self):
        planner.create_task("Read", None, self.db, estimated_minutes=60)
        plan = self.plan(day_start="13:30", day_end="17:00")
        self.assertEqual(self.blocks(plan, "Read"), [("2026-12-16T13:30", "2026-12-16T14:30")])
        self.assertEqual((plan["day_start"], plan["day_end"]), ("13:30", "17:00"))

    def test_nothing_is_planned_on_days_off(self):
        planner.create_task("Read", None, self.db, estimated_minutes=60)
        # Wednesday 16 Dec is a day off: Thursday is the first work day.
        plan = self.plan(work_days=[3, 4])
        self.assertEqual(self.blocks(plan, "Read"), [("2026-12-17T09:00", "2026-12-17T10:00")])
        self.assertFalse(plan["days"][0]["work_day"])
        self.assertTrue(plan["days"][1]["work_day"])

    def test_saved_profile_is_used_by_default(self):
        memory.update_profile({"day_start": "10:00", "focus_minutes": 30, "break_minutes": 0}, self.db)
        planner.create_task("Read", None, self.db, estimated_minutes=60)
        plan = scheduler.build_week_plan(self.db, now=NOW)
        self.assertEqual(
            self.blocks(plan, "Read"),
            [("2026-12-16T10:00", "2026-12-16T10:30"), ("2026-12-16T10:30", "2026-12-16T11:00")],
        )

    def test_pinned_after_deadline_warns_and_unpin_replans(self):
        task = planner.create_task("Essay", "2026-12-16T12:00", self.db, estimated_minutes=60)
        planner.update_task(task["id"], planned_at="2026-12-16T15:00", db_path=self.db)
        plan = self.plan()
        self.assertIn("after its deadline", plan["warnings"][0]["message"])
        planner.update_task(task["id"], clear_plan=True, db_path=self.db)
        self.assertEqual(self.blocks(self.plan(), "Essay"), [("2026-12-16T09:00", "2026-12-16T10:00")])

    def test_pin_in_the_past_is_planned_again(self):
        task = planner.create_task("Missed", None, self.db, estimated_minutes=30)
        planner.update_task(task["id"], planned_at="2026-12-15T09:00", db_path=self.db)
        self.assertEqual(self.blocks(self.plan(), "Missed"), [("2026-12-16T09:00", "2026-12-16T09:30")])

    def test_own_events_can_be_added_edited_and_deleted_but_synced_ones_cannot(self):
        event_id = planner.add_local_event("Dentist", "2026-12-16T10:00", "2026-12-16T11:00", self.db)
        day = self.plan()["days"][0]
        event = next(e for e in day["events"] if e["title"] == "Dentist")
        self.assertTrue(event["editable"])
        self.assertEqual((event["start_at"], event["end_at"]), ("2026-12-16T10:00", "2026-12-16T11:00"))

        self.assertTrue(planner.update_local_event(event_id, "Dentist (moved)", "2026-12-16T14:00",
                                                   "2026-12-16T15:30", self.db))
        event = next(e for e in self.plan()["days"][0]["events"] if e["id"] == event_id)
        self.assertEqual((event["title"], event["start_at"], event["end_at"]),
                         ("Dentist (moved)", "2026-12-16T14:00", "2026-12-16T15:30"))
        with self.assertRaises(ValueError):
            planner.update_local_event(event_id, "x", "2026-12-16T15:00", "2026-12-16T14:00", self.db)

        planner.save_calendar_events("ics", [{"id": "g1", "title": "Synced", "start_at": _utc("2026-12-16T12:00"),
                                              "end_at": _utc("2026-12-16T13:00"), "location": "", "web_url": ""}], self.db)
        self.assertFalse(planner.update_local_event("g1", "Hacked", "2026-12-16T12:00", "2026-12-16T13:00", self.db))
        self.assertFalse(planner.delete_local_event("g1", self.db))
        self.assertTrue(planner.delete_local_event(event_id, self.db))
        titles = [e["title"] for e in self.plan()["days"][0]["events"]]
        self.assertEqual(titles, ["Synced"])

    def test_estimate_validation(self):
        for bad in (0, 4, 2000, "abc", True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    planner.create_task("x", None, self.db, estimated_minutes=bad)
        task = planner.create_task("x", None, self.db, estimated_minutes="90")
        self.assertEqual(task["estimated_minutes"], 90)
        updated = planner.update_task(task["id"], estimated_minutes=30, db_path=self.db)
        self.assertEqual(updated["estimated_minutes"], 30)


if __name__ == "__main__":
    unittest.main()


class TimelineToolTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db = Path(self.temp_dir.name) / "tasks.sqlite3"

    def test_today_timeline_lists_blocks_events_and_warnings(self):
        import agent

        memory.update_profile({"focus_minutes": 480, "break_minutes": 0}, self.db)
        planner.save_calendar_events("demo", [{
            "id": "e1", "title": "Lecture", "start_at": _utc("2026-12-16T10:00"),
            "end_at": _utc("2026-12-16T12:00"), "location": "", "web_url": ""}], self.db)
        planner.create_task("Essay", "2026-12-16T18:00", self.db, estimated_minutes=180)
        planner.create_task("Report", "2026-12-16T13:00", self.db, estimated_minutes=240)
        result = agent.execute_tool("create_timeline", {"scope": "today"}, self.db, NOW)
        self.assertIn("Today:", result)
        self.assertIn("10:00–12:00 Lecture (calendar event)", result)
        self.assertIn("09:00–10:00 #2 Report (part 1 of 2)", result)
        self.assertIn("Warnings", result)
        self.assertIn("#2 Report doesn't fit before its deadline", result)
        self.assertNotIn("Thu", result)  # today only

    def test_week_timeline_shows_days_off_and_bad_scope_falls_back(self):
        import agent

        memory.update_profile({"work_days": [0, 1, 2, 3, 4]}, self.db)
        week = agent.execute_tool("create_timeline", {"scope": "week"}, self.db, NOW)
        self.assertIn("Sat 19 Dec: day off", week)
        self.assertIn("Every task fits", week)
        today = agent.execute_tool("create_timeline", {"scope": "month"}, self.db, NOW)
        self.assertIn("Today: nothing planned", today)

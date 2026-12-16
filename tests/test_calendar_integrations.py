import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from unittest.mock import patch

import calendar_integrations as calendars
import planner


class CalendarApiTests(unittest.TestCase):
    def test_canvas_event_fetch_follows_only_canvas_pagination_links(self):
        user_profile = ({"id": 44}, "")
        courses = ([{"id": 7}], "")
        first_page = (
            [
                {
                    "id": 17,
                    "title": "Assignment",
                    "start_at": "2026-11-27T14:00:00Z",
                    "end_at": "2026-11-27T15:00:00Z",
                    "location_name": "Canvas",
                    "html_url": "https://thomasmore.instructure.com/courses/4",
                }
            ],
            '<https://thomasmore.instructure.com/api/v1/calendar_events?page=2>; rel="next"',
        )
        second_page = (
            [
                {
                    "id": 18,
                    "title": "Lecture",
                    "start_at": "2026-11-28T08:00:00+01:00",
                }
            ],
            "",
        )
        responses = [
            user_profile,
            courses,
            first_page,
            second_page,
            ([], ""),
        ]
        with patch("calendar_integrations._api_get", side_effect=responses) as get:
            events = calendars._fetch_canvas_events("fake-token", "start", "end")

        self.assertEqual([event["title"] for event in events], ["Assignment", "Lecture"])
        self.assertEqual(events[0]["start_at"], "2026-11-27T14:00:00+00:00")
        self.assertEqual(get.call_count, 5)
        assignment_query = parse_qs(urlparse(get.call_args_list[-1].args[0]).query)
        self.assertEqual(assignment_query["type"], ["assignment"])
        self.assertEqual(
            assignment_query["context_codes[]"], ["user_44", "course_7"]
        )

    def test_canvas_rejects_non_canvas_pagination_links(self):
        response = (
            [{"id": 1, "title": "Assignment", "start_at": "2026-11-27T14:00:00Z"}],
            '<https://example.com/steal-token>; rel="next"',
        )
        with patch(
            "calendar_integrations._api_get",
            side_effect=[({"id": 1}, ""), ([], ""), response],
        ):
            with self.assertRaisesRegex(
                calendars.CalendarIntegrationError, "unsafe pagination"
            ):
                calendars._fetch_canvas_events("fake-token", "start", "end")

    def test_sync_saves_both_connected_calendars(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        db_path = Path(temp_dir.name) / "tasks.sqlite3"
        canvas_events = [
            {
                "id": "c1",
                "title": "Canvas assignment",
                "start_at": "2026-11-27T14:00:00+00:00",
                "end_at": None,
                "location": "",
                "web_url": "",
            }
        ]
        outlook_events = [
            {
                "id": "o1",
                "title": "Outlook meeting",
                "start_at": "2026-11-27T15:00:00+00:00",
                "end_at": None,
                "location": "",
                "web_url": "",
            }
        ]
        credentials = {"canvas_token": "secret", "outlook_cache": "encrypted cache"}
        statuses = {
            "canvas": {"connected": True},
            "outlook": {"connected": True},
        }
        with patch("calendar_integrations._load_credentials", return_value=credentials):
            with patch("calendar_integrations.connection_status", return_value=statuses):
                with patch("calendar_integrations._fetch_canvas_events", return_value=canvas_events):
                    with patch("calendar_integrations._outlook_access_token", return_value="access token"):
                        with patch("calendar_integrations._fetch_outlook_events", return_value=outlook_events):
                            result = calendars.sync_calendars(db_path)

        self.assertEqual(result["providers"]["canvas"]["event_count"], 1)
        self.assertEqual(result["providers"]["outlook"]["event_count"], 1)
        self.assertEqual(
            {
                event["title"]
                for event in planner.get_calendar_events(
                    "upcoming",
                    db_path,
                    now=datetime(2026, 11, 27, 9, 0, tzinfo=timezone.utc),
                )
            },
            {"Canvas assignment", "Outlook meeting"},
        )


SAMPLE_ICS = b"""BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//Test//EN
BEGIN:VEVENT
UID:weekly-1
DTSTART:20261201T090000Z
DTEND:20261201T100000Z
RRULE:FREQ=WEEKLY;COUNT=4
SUMMARY:Weekly gym
LOCATION:Campus
END:VEVENT
BEGIN:VEVENT
UID:allday-1
DTSTART;VALUE=DATE:20261210
DTEND;VALUE=DATE:20261211
SUMMARY:Birthday
END:VEVENT
BEGIN:VEVENT
UID:cancelled-1
DTSTART:20261209T120000Z
SUMMARY:Cancelled lunch
STATUS:CANCELLED
END:VEVENT
END:VCALENDAR
"""


class IcsFeedTests(unittest.TestCase):
    def test_webcal_links_become_https_and_http_is_refused(self):
        self.assertEqual(
            calendars._normalize_ics_url(" webcal://example.com/cal.ics "),
            "https://example.com/cal.ics",
        )
        with self.assertRaises(ValueError):
            calendars._normalize_ics_url("http://example.com/cal.ics")
        with self.assertRaises(ValueError):
            calendars._normalize_ics_url("not a link")

    def test_parse_expands_repeats_and_skips_cancelled_events(self):
        events = calendars._parse_ics_events(
            SAMPLE_ICS,
            "2026-12-07T00:00:00+00:00",
            "2026-12-21T00:00:00+00:00",
        )
        titles = sorted(event["title"] for event in events)
        # Weekly gym repeats on Dec 8 and Dec 15 inside the window; Dec 1 is before it.
        self.assertEqual(titles, ["Birthday", "Weekly gym", "Weekly gym"])
        gym_starts = sorted(e["start_at"] for e in events if e["title"] == "Weekly gym")
        self.assertEqual(
            gym_starts,
            ["2026-12-08T09:00:00+00:00", "2026-12-15T09:00:00+00:00"],
        )
        self.assertEqual(len({event["id"] for event in events}), 3)

    def test_non_calendar_response_gives_friendly_error(self):
        with self.assertRaises(calendars.CalendarIntegrationError):
            calendars._parse_ics_events(
                b"<html>Sign in</html>",
                "2026-12-07T00:00:00+00:00",
                "2026-12-21T00:00:00+00:00",
            )

    def test_feed_events_are_saved_and_disconnect_removes_them(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        db_path = Path(temp_dir.name) / "tasks.sqlite3"
        stored = {"ics_url": "https://example.com/cal.ics"}
        feed_events = calendars._parse_ics_events(
            SAMPLE_ICS, "2026-12-07T00:00:00+00:00", "2026-12-21T00:00:00+00:00"
        )
        with patch("calendar_integrations._load_credentials", side_effect=lambda *_: dict(stored)):
            with patch("calendar_integrations._save_credentials", side_effect=lambda c, *_: stored.clear() or stored.update(c)):
                with patch("calendar_integrations._fetch_ics_events", return_value=feed_events):
                    result = calendars.sync_calendars(db_path)
                self.assertEqual(result["providers"]["ics"]["event_count"], 3)
                now = datetime(2026, 12, 8, 0, 0, tzinfo=timezone.utc)
                # The 7-day window from Dec 8 holds the Dec 8 gym and the birthday.
                self.assertEqual(
                    len(planner.get_calendar_events("upcoming", db_path, now=now)), 2
                )
                status = calendars.disconnect_calendar("ics", db_path)
        self.assertFalse(status["ics"]["connected"])
        self.assertEqual(planner.get_calendar_events("upcoming", db_path, now=now), [])


if __name__ == "__main__":
    unittest.main()

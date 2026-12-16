import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import agent
import memory

NOW = datetime(2026, 12, 16, 10, 0)


class FakeClient:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return iter(self.replies.pop(0))


def _chunk(content):
    return SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=[]))


class MemoryTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "tasks.sqlite3"


class ProfileTests(MemoryTestCase):
    def test_defaults(self):
        self.assertEqual(memory.get_profile(self.db), memory.DEFAULT_PROFILE)

    def test_update_is_saved_and_merged(self):
        memory.update_profile({"day_start": "8:30", "work_days": "weekdays"}, self.db)
        profile = memory.get_profile(self.db)
        self.assertEqual(profile["day_start"], "08:30")
        self.assertEqual(profile["work_days"], [0, 1, 2, 3, 4])
        self.assertEqual(profile["day_end"], "21:00")  # untouched

    def test_clock_formats(self):
        cases = {"9": "09:00", "9am": "09:00", "6pm": "18:00", "6.30pm": "18:30", "18:00": "18:00",
                 "12am": "00:00", "12pm": "12:00", "17h": "17:00", "24:00": "23:59"}
        for text, expected in cases.items():
            self.assertEqual(memory.parse_clock(text), expected, text)
        for bad in ("25:00", "13pm", "noon-ish", "", "9:75"):
            with self.assertRaises(ValueError, msg=bad):
                memory.parse_clock(bad)

    def test_day_names(self):
        self.assertEqual(memory._parse_days(["Monday", "wed", "friday"]), [0, 2, 4])
        self.assertEqual(memory._parse_days("mon, tue and thu"), [0, 1, 3])
        self.assertEqual(memory._parse_days("weekends"), [5, 6])
        for bad in ([], ["Funday"], "mo", [True]):
            with self.assertRaises(ValueError, msg=bad):
                memory._parse_days(bad)

    def test_invalid_profiles_save_nothing(self):
        for changes in ({"day_start": "22:00"}, {"day_end": "09:30"}, {"focus_minutes": 5},
                        {"break_minutes": 500}, {"bedtime": "22:00"}, {"focus_minutes": "long"}):
            with self.assertRaises(ValueError, msg=changes):
                memory.update_profile(changes, self.db)
        self.assertEqual(memory.get_profile(self.db), memory.DEFAULT_PROFILE)

    def test_reset(self):
        memory.update_profile({"focus_minutes": 45}, self.db)
        memory.reset_profile(self.db)
        self.assertEqual(memory.get_profile(self.db)["focus_minutes"], 90)


class FactTests(MemoryTestCase):
    def test_add_dedupe_find_delete(self):
        fact = memory.add_fact("  I focus best   in the morning ", "user", self.db)
        self.assertEqual(fact["text"], "I focus best in the morning")
        self.assertEqual(memory.add_fact("i focus best in the morning", "chat", self.db)["id"], fact["id"])
        memory.add_fact("Statistics is my hardest course", "chat", self.db)
        self.assertEqual(memory.find_fact("the statistics thing", self.db)["text"],
                         "Statistics is my hardest course")
        self.assertIsNone(memory.find_fact("football", self.db))
        self.assertTrue(memory.delete_fact(fact["id"], self.db))
        self.assertFalse(memory.delete_fact(fact["id"], self.db))
        self.assertEqual(len(memory.list_facts(self.db)), 1)

    def test_limits(self):
        for bad in ("", "   ", "x" * 201, None):
            with self.assertRaises(ValueError):
                memory.add_fact(bad, "user", self.db)
        for number in range(memory.MAX_FACTS):
            memory.add_fact(f"fact {number}", "user", self.db)
        with self.assertRaises(ValueError):
            memory.add_fact("one too many", "user", self.db)

    def test_memory_prompt(self):
        memory.update_profile({"day_start": "08:00", "day_end": "17:00", "work_days": "weekdays"}, self.db)
        memory.add_fact("I'm a student at Thomas More", "user", self.db)
        prompt = memory.memory_prompt(self.db)
        self.assertIn("works 08:00–17:00, Monday to Friday", prompt)
        self.assertIn("- I'm a student at Thomas More", prompt)


class AgentMemoryTests(MemoryTestCase):
    def tool(self, arguments, request_text):
        return agent.execute_tool("update_memory", arguments, self.db, NOW, request_text)

    def test_saves_preferences(self):
        result = self.tool({"day_start": "8:30", "day_end": "5pm", "work_days": ["Monday", "Tuesday",
                            "Wednesday", "Thursday", "Friday"], "focus_minutes": 50},
                           "I work from 8:30 to 5pm on weekdays and can focus for 50 minutes")
        self.assertIn("works 08:30–17:00, Monday to Friday", result)
        self.assertEqual(memory.get_profile(self.db)["focus_minutes"], 50)

    def test_weekdays_in_the_request_fill_missing_work_days(self):
        self.tool({"day_start": "8:30"}, "I work from 8:30 on weekdays")
        self.assertEqual(memory.get_profile(self.db)["work_days"], [0, 1, 2, 3, 4])
        self.tool({"day_end": "18:00"}, "I stop at 6pm")  # no days mentioned: unchanged
        self.assertEqual(memory.get_profile(self.db)["work_days"], [0, 1, 2, 3, 4])

    def test_remember_and_forget(self):
        result = self.tool({"remember": "Statistics is my hardest course"},
                           "Remember that statistics is my hardest course")
        self.assertIn("Remembered", result)
        result = self.tool({"forget": "statistics"}, "Forget the statistics thing")
        self.assertIn("Forgot: 'Statistics is my hardest course'", result)
        self.assertEqual(memory.list_facts(self.db), [])

    def test_no_preference_in_the_request_saves_nothing(self):
        result = self.tool({"day_start": "07:00"}, "What's due tomorrow?")
        self.assertTrue(result.startswith("Error"))
        self.assertEqual(memory.get_profile(self.db)["day_start"], "09:00")

    def test_invented_memory_is_refused(self):
        result = self.tool({"remember": "User loves football and plays on Sundays"},
                           "Remember that I'm a morning person")
        self.assertTrue(result.startswith("Error"))
        self.assertEqual(memory.list_facts(self.db), [])

    def test_invalid_value_is_an_error_not_a_crash(self):
        result = self.tool({"day_start": "25:00"}, "I start work at 25:00")
        self.assertTrue(result.startswith("Error"))

    def test_memory_is_in_the_system_prompt(self):
        memory.add_fact("I focus best in the morning", "user", self.db)
        client = FakeClient([_chunk("Hi")])
        list(agent.run_agent("hello", [], self.db, now=NOW, model="test", client=client))
        system = client.calls[0]["messages"][0]["content"]
        self.assertIn("I focus best in the morning", system)
        self.assertIn("focus blocks of 90 min", system)


class HistoryTests(unittest.TestCase):
    def test_short_history_has_no_summary(self):
        history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello!"}]
        self.assertIsNone(agent.summarize_history(history))

    def test_older_messages_are_condensed(self):
        history = []
        for number in range(10):
            history.append({"role": "user", "content": f"question {number}"})
            history.append({"role": "assistant", "content": f"Answer {number}. More detail here."})
        summary = agent.summarize_history(history)
        # 20 messages: the last 8 are sent in full, the 12 before are condensed.
        self.assertIn("- User asked: question 0", summary)
        self.assertIn("- You answered: Answer 5.", summary)
        self.assertNotIn("question 6", summary)
        self.assertNotIn("More detail", summary)

    def test_very_long_history_is_capped(self):
        history = [{"role": "user", "content": "x" * 500 + str(i)} for i in range(60)]
        summary = agent.summarize_history(history)
        self.assertIn("(36 even older messages left out)", summary)
        self.assertLess(len(summary), 3000)

    def test_summary_goes_into_the_single_system_message(self):
        history = [{"role": "user", "content": f"q{i}"} for i in range(12)]
        with tempfile.TemporaryDirectory() as folder:
            client = FakeClient([_chunk("Hi")])
            list(agent.run_agent("hello", history, Path(folder) / "t.sqlite3", now=NOW,
                                 model="test", client=client))
        sent = client.calls[0]["messages"]
        self.assertEqual([m["role"] for m in sent].count("system"), 1)
        self.assertIn("User asked: q0", sent[0]["content"])
        self.assertEqual(len(sent), 1 + agent.MAX_HISTORY_MESSAGES + 1)


if __name__ == "__main__":
    unittest.main()

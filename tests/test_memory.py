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

    def test_memory_and_time_go_in_the_context_not_the_system_prompt(self):
        memory.add_fact("I focus best in the morning", "user", self.db)
        client = FakeClient([_chunk("Hi")])
        list(agent.run_agent("hello", [], self.db, now=NOW, model="test", client=client))
        sent = client.calls[0]["messages"]
        # The system prompt is always identical, so Ollama can cache it.
        self.assertEqual(sent[0]["content"], agent.SYSTEM_PROMPT)
        last = sent[-1]["content"]
        self.assertIn("I focus best in the morning", last)
        self.assertIn("focus blocks of 90 min", last)
        self.assertIn("Wednesday 16 December 2026, 10:00", last)
        self.assertTrue(last.endswith("[User's message]\nhello"))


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
        # 20 messages: the last 6 are sent in full, the 14 before are condensed.
        self.assertIn("- User asked: question 0", summary)
        self.assertIn("- You answered: Answer 6.", summary)
        self.assertNotIn("question 7", summary)
        self.assertNotIn("More detail", summary)

    def test_very_long_history_is_capped(self):
        history = [{"role": "user", "content": "x" * 500 + str(i)} for i in range(60)]
        summary = agent.summarize_history(history)
        self.assertIn("(38 even older messages left out)", summary)
        self.assertLess(len(summary), 3000)

    def test_summary_goes_into_the_context(self):
        history = [{"role": "user", "content": f"q{i}"} for i in range(12)]
        with tempfile.TemporaryDirectory() as folder:
            client = FakeClient([_chunk("Hi")])
            list(agent.run_agent("hello", history, Path(folder) / "t.sqlite3", now=NOW,
                                 model="test", client=client))
        sent = client.calls[0]["messages"]
        self.assertEqual([m["role"] for m in sent].count("system"), 1)
        self.assertIn("User asked: q0", sent[-1]["content"])
        self.assertEqual(len(sent), 1 + agent.MAX_HISTORY_MESSAGES + 1)


class GuardTests(MemoryTestCase):
    def run_agent(self, question, *replies):
        client = FakeClient(*replies)
        events = list(agent.run_agent(question, [], self.db, now=NOW, model="test", client=client))
        answer = ""
        for event in events:
            if event["type"] == "reset":
                answer = ""
            elif event["type"] == "token":
                answer += event["text"]
        return answer, client, events

    def test_task_question_answered_without_tools_is_retried_with_tools(self):
        import planner

        planner.create_task("Pay phone bill", "2026-12-17T12:00", self.db, estimated_minutes=15)
        call = SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(name="create_timeline", arguments={"scope": "today"}))]))
        answer, client, _ = self.run_agent(
            "Plan my day",
            [_chunk("At 17:00, buy groceries.")],  # made up from old messages
            [call],
            [_chunk("09:00–09:15 #1 Pay phone bill.")],
        )
        self.assertEqual(answer, "09:00–09:15 #1 Pay phone bill.")
        sent = [m["content"] for m in client.calls[-1]["messages"]]
        self.assertIn(agent.NO_TOOL_NUDGE.format(tool="create_timeline"), sent)

    def test_false_change_claim_is_never_shown(self):
        import planner

        planner.create_task("Pay phone bill", None, self.db)
        answer, client, events = self.run_agent(
            "Mark the phone bill as done",
            [_chunk("The task #1 Pay phone bill has been marked as done.")],
            [_chunk("I have marked it as done.")],
        )
        self.assertEqual(answer, agent.NOT_CHANGED)
        self.assertFalse(planner.get_task(1, self.db)["completed"])
        self.assertNotIn({"type": "tasks_changed"}, events)

    def test_real_change_is_not_flagged(self):
        import planner

        planner.create_task("Pay phone bill", None, self.db)
        call = SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(
                name="complete_task", arguments={"task_id": 1, "task_title": "Pay phone bill"}))]))
        answer, _, _ = self.run_agent(
            "Mark the phone bill as done", [call], [_chunk("Marked #1 Pay phone bill as done.")])
        self.assertEqual(answer, "Marked task #1 'Pay phone bill' as done.")
        self.assertTrue(planner.get_task(1, self.db)["completed"])

    def test_deadline_comes_from_the_users_words(self):
        import planner

        call = SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(
                name="add_task", arguments={"title": "Literature review", "deadline": "2026-12-22 17:00"}))]))
        self.run_agent("Add a literature review due Friday at 17:00", [call], [_chunk("Added.")])
        self.assertEqual(planner.list_tasks(self.db)[0]["due_at"], "2026-12-18T17:00")

    def test_recommend_task_returns_one_task_with_reasons(self):
        import planner

        self.assertIn("no open tasks", agent.execute_tool("recommend_task", {}, self.db, NOW))
        planner.create_task("Tidy desk", None, self.db, estimated_minutes=30)
        planner.create_task("Pay phone bill", "2026-12-15T12:00", self.db, estimated_minutes=15)
        result = agent.execute_tool("recommend_task", {}, self.db, NOW)
        self.assertTrue(result.startswith("Start with #2 Pay phone bill: OVERDUE"))
        self.assertIn("because: overdue", result)
        self.assertIn("After that: #1 Tidy desk", result)

    def test_added_task_confirmation_is_exact(self):
        call = SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(
                name="add_task", arguments={"title": "Call mum", "deadline": "tomorrow 18:00"}))]))
        answer, client, _ = self.run_agent("Add call mum for tomorrow at 6pm", [call])
        self.assertEqual(answer, "Added #1 Call mum: due tomorrow at 18:00, planned in your week at 18:00 on Thu 17 Dec.")
        self.assertEqual(len(client.calls), 1)  # no extra model round

    def test_estimate_invented_by_the_model_is_dropped(self):
        import planner

        call = SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(
                name="add_task", arguments={"title": "Literature review", "estimated_minutes": 900}))]))
        self.run_agent("Add a literature review", [call])
        task = planner.list_tasks(self.db)[0]
        self.assertIsNone(task["estimated_minutes"])  # left for the AI estimator

    def test_estimate_given_by_the_user_is_kept(self):
        import planner

        call = SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(
                name="add_task", arguments={"title": "Call mum", "estimated_minutes": 20}))]))
        self.run_agent("Add call mum, it takes 20 minutes", [call])
        task = planner.list_tasks(self.db)[0]
        self.assertEqual((task["estimated_minutes"], task["estimate_source"]), (20, "user"))

    def test_unsaved_preference_is_nudged_into_update_memory(self):
        timeline = SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(name="create_timeline", arguments={"scope": "week"}))]))
        save = SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(
                name="update_memory", arguments={"day_start": "09:00", "day_end": "17:00"}))]))
        answer, client, _ = self.run_agent(
            "I work from 9 to 17 on weekdays",
            [timeline], [_chunk("Here is your week.")], [save])
        self.assertEqual(memory.get_profile(self.db)["day_end"], "17:00")
        self.assertEqual(memory.get_profile(self.db)["work_days"], [0, 1, 2, 3, 4])
        self.assertTrue(answer.startswith("Saved preferences"))

    def test_preference_statements(self):
        yes = ["I work from 9 to 17 on weekdays", "I usually start at 8", "I can focus for an hour",
               "Remember that statistics is my hardest course", "Forget the statistics thing",
               "My working hours are 9 to 5", "Thanks. I study best in the morning",
               "I need 10-minute breaks"]
        no = ["What should I start with?", "Should I start with the report?", "When do I work on it?",
              "What do I need to do today?", "Do you remember my hours?", "Plan my day",
              "Mark the phone bill as done"]
        for text in yes:
            self.assertTrue(agent.is_preference_statement(text), text)
        for text in no:
            self.assertFalse(agent.is_preference_statement(text), text)

    def test_memory_fields_the_user_did_not_mention_are_dropped(self):
        save = SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(name="update_memory", arguments={
                "day_start": "09:00", "day_end": "17:00", "focus_minutes": 60, "break_minutes": 10,
                "remember": "I work from 9 to 17"}))]))
        answer, _, _ = self.run_agent("I work from 9 to 17 and can focus for 60 minutes at a time", [save])
        profile = memory.get_profile(self.db)
        self.assertEqual((profile["day_end"], profile["focus_minutes"]), ("17:00", 60))
        self.assertEqual(profile["break_minutes"], 15)  # not mentioned: unchanged
        self.assertEqual(memory.list_facts(self.db), [])  # didn't ask to remember
        self.assertNotIn("Remembered", answer)

    def test_preferences_from_text(self):
        self.assertEqual(
            agent.preferences_from_text("I work from 9 to 17 on weekdays and can focus for 60 minutes at a time"),
            {"day_start": "09:00", "day_end": "17:00", "work_days": "weekdays", "focus_minutes": 60})
        self.assertEqual(agent.preferences_from_text("I study 8:30am - 4pm with 10-minute breaks"),
                         {"day_start": "08:30", "day_end": "16:00", "break_minutes": 10})
        self.assertEqual(agent.preferences_from_text("I can focus for an hour"), {"focus_minutes": 60})
        self.assertEqual(agent.preferences_from_text("Remember that stats is hard"), {})

    def test_users_words_complete_the_models_partial_save(self):
        save = SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(name="update_memory", arguments={
                "day_start": "09:00", "focus_minutes": 60}))]))  # dropped day_end and the days
        self.run_agent("I work from 9 to 17 on weekdays and can focus for 60 minutes at a time", [save])
        profile = memory.get_profile(self.db)
        self.assertEqual((profile["day_start"], profile["day_end"], profile["work_days"], profile["focus_minutes"]),
                         ("09:00", "17:00", [0, 1, 2, 3, 4], 60))

    def test_question_cannot_change_memory(self):
        save = SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(
                name="update_memory", arguments={"work_days": ["Monday", "Friday"]}))]))
        self.run_agent("What should I start with?", [save], [_chunk("Start with the bill.")])
        self.assertEqual(memory.get_profile(self.db), memory.DEFAULT_PROFILE)

    def test_planned_time_vs_deadline(self):
        self.assertEqual(agent.planned_time_from_request("Add “call the bank” for tomorrow at 10am", NOW),
                         "2026-12-17T10:00")
        self.assertEqual(agent.planned_time_from_request("call mum on Friday at 18:00", NOW), "2026-12-18T18:00")
        for text in ("Add a review due Friday at 17:00", "Finish it by tomorrow at 6pm",
                     "Add laundry for tomorrow", "Report before Friday at 9am"):
            self.assertIsNone(agent.planned_time_from_request(text, NOW), text)

    def test_task_with_a_time_to_do_it_is_pinned_there(self):
        import planner
        import scheduler

        call = SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(
                name="add_task", arguments={"title": "call the bank", "deadline": "tomorrow 10:00"}))]))
        answer, _, _ = self.run_agent("Add “call the bank” for tomorrow at 10am", [call])
        self.assertIn("planned in your week at 10:00 on Thu 17 Dec", answer)
        task = planner.list_tasks(self.db)[0]
        self.assertEqual((task["due_at"], task["planned_at"]), ("2026-12-17T10:00", "2026-12-17T10:00"))
        plan = scheduler.build_week_plan(self.db, NOW)
        blocks = [b for day in plan["days"] for b in day["blocks"]]
        self.assertEqual((blocks[0]["start_at"], blocks[0]["pinned"]), ("2026-12-17T10:00", True))
        self.assertEqual(plan["warnings"], [])  # starting at the deadline isn't "late"

    def test_instruction_answered_with_another_tool_is_redone(self):
        import planner

        timeline = SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(name="create_timeline", arguments={"scope": "week"}))]))
        add = SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(
                name="add_task", arguments={"title": "Hospital", "deadline": "friday 11pm"}))]))
        answer, client, _ = self.run_agent(
            "Add Hospital for friday 11pm",
            [timeline], [_chunk("Here is your planned week.")], [add])
        self.assertTrue(answer.startswith("Added #1 Hospital: due in 2 days"), answer)
        self.assertIn("planned in your week at 23:00 on Fri 18 Dec", answer)
        sent = [m["content"] for m in client.calls[-1]["messages"]]
        self.assertIn(agent.NOT_DONE_NUDGE.format(tool="add_task"), sent)

    def test_instruction_never_done_says_so(self):
        import planner

        answer, _, _ = self.run_agent(
            "Add Hospital for friday 11pm", [_chunk("Here is your planned week.")], [_chunk("Sure.")])
        self.assertEqual(answer, agent.NOT_DONE)
        self.assertEqual(planner.list_tasks(self.db), [])

    def test_deadline_phrases(self):
        cases = {
            "due Friday at 17:00": "2026-12-18T17:00",
            "by tomorrow 6pm": "2026-12-17T18:00",
            "in 3 days": "2026-12-19T23:59",
            "next Monday": "2026-12-21T23:59",
        }
        for text, expected in cases.items():
            self.assertEqual(agent.deadline_from_request(text, NOW), expected, text)
        for text in ("move it from Friday to Monday", "no date here", "Friday 5"):
            self.assertIsNone(agent.deadline_from_request(text, NOW), text)


if __name__ == "__main__":
    unittest.main()

# Daybook — live demo script

A tested sequence for a 15-minute live demo. Every chat question below was
rehearsed against `qwen2.5:3b` on a laptop CPU with the demo data; the times
are what it took there. Follow the order: it is chosen so the model always has
a short, recent conversation (faster and more reliable).

> **Golden rule:** while the model is thinking, *talk*. Each answer takes
> 15–70 seconds on a CPU. The status line under the question ("Picking a
> task…", "Planning your time…") shows which tool the agent is calling — point
> at it.

---

## The day before

1. `ollama pull qwen2.5:3b` (once) and check `ollama list`.
2. `python -m pip install -r requirements.txt`
3. `python -m pytest` → **all tests pass** (screenshot it, in case you want to
   show it).
4. Do one full run-through of this script.

## 10 minutes before

1. **Plug the laptop in and switch off sleep** (Windows Settings → System →
   Power → *Screen and sleep*: Never). A sleeping laptop stops Ollama mid-answer.
2. Close heavy apps (Teams, games, many browser tabs): the model runs on the CPU.
3. Make sure Ollama is running (llama icon in the system tray).
4. Start Daybook in demo mode:

   ```powershell
   python app.py --demo
   ```

   It prints `DEMO MODE: fresh sample data in data/demo …` and
   `Daily Planner is running at http://127.0.0.1:8000`. Demo mode uses a
   separate database, reset with sample tasks and events on every start, so
   **your own tasks and calendar never appear on the projector**.
5. Open <http://127.0.0.1:8000>. Top right should say **Ollama ready**.
6. Click **New chat**, then **warm up the model**: type `Hi` and wait for the
   reply. The very first question after starting loads the model and reads the
   tool definitions (~1–2 minutes); afterwards those are cached.
7. Windows may show reminder pop-ups for the overdue sample tasks right after
   starting — that's the reminder feature working. Leave them, you'll show it
   in step 7.
8. Click **New chat** again so the audience sees a clean conversation.

---

## The demo (15 minutes)

The clock starts after the warm-up above. Times in the last column are how
long the model took in rehearsal; talk through them.

| Clock | # | Do / say | Expected result | Model time |
|-------|---|----------|-----------------|------------|
| 0:00 | 1 | **Intro**: "Daybook is a local planning assistant. The AI runs on this laptop with Ollama, model qwen2.5:3b. No cloud, my data stays here. It manages tasks, plans my week around my calendar and working hours, and tells me what to start with." | — | — |
| 1:00 | 2 | **Tour, no AI**: the task list sorted by priority, ★ *Start here*, and the week view (tasks time-blocked around the AI lecture). Hover the **High · 92** chip on *Pay phone bill*: "The AI doesn't decide the priority. Python computes a score from deadline, effort and importance, and every point is listed." Drag a task block to another time: "I can move anything by hand; if I drop it past its deadline, the deadline in the list moves along." | Tooltip: *overdue +60, importance 4/5 +22, quick win +10*. Toast after the drag. | — |
| 2:30 | 3 | Click the suggestion **What should I start with?** While it thinks, point at the status line: "That's the agent calling its `recommend_task` tool." | Recommends **#2 Pay phone bill**: overdue, quick (15 min), high priority. | ~30 s |
| 4:00 | 4 | Click **Plan my day**. While it answers, scroll to **Your week**: "The same plan, visually. Big tasks are split into focus blocks with breaks, calendar events are blocked, and it warns when something can't be finished in time." | Time-blocked list for today: phone bill first, tasks around the lecture, the 4-hour login bug split into 90-min blocks. Same times as the grid. | ~60 s |
| 6:00 | 5 | Type: `Add a task: write a 10-page literature review, due Friday at 17:00` — "Python parses 'Friday' itself; small models get weekdays wrong." | **Added #19 Write 10-page literature review: due tomorrow at 17:00.** The list shows *AI is estimating…* | ~15 s |
| 6:30 | 6 | While the estimate runs: **🔔 Reminders** → **Send test notification**. "Reminders go out 24 h and 2 h before a deadline and when overdue, never twice." | Windows pop-up bottom right. | — |
| 7:30 | 7 | The estimate appears. Click the new task's title: show the AI's reason, the priority breakdown, and that time, importance and priority can all be overridden. "The model returns JSON that Python validates; if the model fails, a keyword guess is used, so a task never stays without an estimate." Close. | Dialog shows *AI: "…"* and the score reasons. | ~60 s after step 5 |
| 8:30 | 8 | Click **New chat**, then type: `I work from 9 to 17 on weekdays and can focus for 60 minutes at a time`. Open **⚙ Preferences** to show it's stored. | **Saved preferences: works 09:00–17:00, Monday to Friday; focus blocks of 60 min…** Weekend becomes *day off*, blocks are max 1 h. | ~45 s |
| 10:00 | 9 | Type: `Mark the phone bill as done` | **Marked task #2 'Pay phone bill' as done.** ★ *Start here* moves to the next task. | ~20 s |
| 10:45 | 10 | **Robustness**: "It must never crash." Right-click the Ollama tray icon → **Quit Ollama**, then ask anything. Start Ollama again afterwards. Do this last: the next answer after a restart is slow. | *Can't reach Ollama. Start the Ollama app and try again.* Task list and week keep working. | instant |
| 11:45 | 11 | **How it works** (pick from the next section): (a) the agent: 10 tools, every argument validated in Python, errors go back to the model; (b) **the rehearsal story**: the model once said "the phone bill has been marked as done" without changing anything — now a change is only shown when a tool really made it, and dates/hours/durations come from Python; (c) `model_comparison.md` (why qwen2.5:3b) and run `python -m pytest` live (all pass in ~10 s). | — | — |
| 14:00 | 12 | **Buffer / questions.** If something was slow earlier, this minute absorbs it. | — | — |

**Rules on the day**

- Ask only the rehearsed questions above, in this order.
- If an answer is odd: "small local models aren't perfect — that's why the important parts are checked in Python", click **New chat**, ask again.
- If the model fails to change something, do it in the task list. The app never depends on the model for that.
- Running late? Skip step 6 (notification) and shorten step 11 to the rehearsal story.
- Extras only if there's time left (less rehearsed): `Add “call the bank” for tomorrow at 10am` (pins it at 10:00 in the week).

---

## What to say about the AI design (for questions)

- **Tools, not memory.** The model reads and changes data only through 10 tools
  (`list_tasks`, `recommend_task`, `create_timeline`, `add_task`,
  `complete_task`, `update_task`, `delete_task`, `estimate_task`,
  `update_memory`, `list_calendar_events`). Every argument is validated in
  Python; errors go back to the model as text so it can correct itself.
- **Guards against a small model's mistakes** (each one found while testing):
  - It may only change a task the user actually mentioned, and the ID must
    match the title (qwen2.5:7b once deleted the wrong task).
  - If it *claims* a change without calling a tool, the claim is never shown;
    it is asked once more, and otherwise says honestly that nothing changed.
  - If it answers a task question without looking anything up (copying an
    old answer), the answer is hidden and it is told to call the right tool.
  - Deadlines ("Friday 17:00"), timeline scope ("my *day*") and durations come
    from the user's own words, parsed by Python.
  - Memory can only change when the message actually states a preference, and
    only the fields the user mentioned.
  - A successful change is confirmed with the tool's exact result.
- **Speed on a CPU.** The system prompt + tool schemas (~2,000 tokens) never
  change, so Ollama caches them: reading them costs ~45 s once, then ~0 s.
  The changing context (date/time, memory, a summary of older messages) is
  added to the latest message instead. Answers are capped in length.
- **Context window.** Ollama is set to 8,192 tokens; with the default 4,096 a
  longer chat pushed the tool definitions out and the model stopped using
  tools. Older messages are condensed into one-line summaries.
- **Explainable priority.** The LLM only estimates minutes and importance (as
  validated JSON); the score is plain Python arithmetic with listed reasons.

---

## If something goes wrong

| Problem | What to do |
|---------|------------|
| An answer takes more than ~2 minutes | Keep talking about the UI (week view, priority tooltip, preferences). The first answer after a restart is the slow one — that's why you warm up. |
| You want to ask an extra, broad question ("What do I need to do today?") | Click **New chat** first. Late in a long conversation the model called four tools in a row for it and took ~4 minutes (rehearsal); in a fresh chat it takes ~1.5 minutes. |
| The answer is odd or off-topic | Say "small local models aren't perfect — that's why the important parts are guarded in Python", click **New chat** and ask again. Short conversations work best. |
| "Can't reach Ollama" when you didn't plan it | Start Ollama from the Start menu, wait ~10 s, ask again (the first answer will be slow). |
| The model refuses or fails to change something | It will say nothing was changed. Do it in the UI instead (tick the checkbox, click a task to edit) — that's a feature: the UI never depends on the model. |
| Page looks stale | Refresh the browser (the chat history is kept). |
| Need a clean start | Stop the app (Ctrl+C) and run `python app.py --demo` again: the demo data is reset. Warm up again. |

## Afterwards

Stop the app with **Ctrl+C**. Your own planner is untouched: run `python app.py`
(without `--demo`) to get your own tasks and calendars back.

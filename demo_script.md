# Daybook — live demo script

A tested sequence for a ~10-minute live demo. Every chat question below was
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

## The demo

| # | Do / say | Expected result | Time |
|---|----------|-----------------|------|
| 1 | **Intro (30 s)**: "Daybook is a local planning assistant. The AI runs on this laptop with Ollama, model qwen2.5:3b — no cloud, my data stays here." Point at the task list, the ★ *Start here* task and the week view. | — | — |
| 2 | Click the suggestion **What should I start with?** | Recommends **#2 Pay phone bill**: overdue, quick (15 min), high priority. | ~30 s |
| 3 | While it answers: hover the **High · 92** chip on *Pay phone bill*. "The AI doesn't decide the priority: Python computes a score from deadline, effort and importance, and every point is listed." | Tooltip: *overdue +60, importance 4/5 +22, quick win +10*. | — |
| 4 | Click **Plan my day** | A time-blocked list for today: phone bill first, tasks around the AI lecture, the 4-hour login bug split into 90-min focus blocks with breaks. | ~60 s |
| 5 | While it answers, scroll to **Your week**: "The same plan, visually. Big tasks are split, calendar events are blocked, and Daybook warns when something can't be finished in time" (warnings above the grid). Drag a task block to show it can be moved (pins it), and back. | Same times in the chat and the grid. | — |
| 6 | Type: `Add a task: write a 10-page literature review, due Friday at 17:00` | **Added #19 Write 10-page literature review: due tomorrow at 17:00.** "Python parsed 'Friday' itself — small models get weekdays wrong." In the list it shows *AI is estimating…* | ~15 s |
| 7 | While the estimate runs (~1 min): click **🔔 Reminders** → **Send test notification**. "Reminders go out 24 h and 2 h before a deadline and when overdue, as Windows notifications, never twice." | Windows pop-up bottom right. | — |
| 8 | Back to the new task: the estimate appears (several hours, **importance 4/5**; in rehearsals 4–12 h). Click its title to open it: show the AI's reason and the priority breakdown, and that you can override time, importance and priority. Close. | Dialog shows *AI: "…"* and the score reasons. | ~60 s after step 6 |
| 9 | Click **New chat**, then type: `I work from 9 to 17 on weekdays and can focus for 60 minutes at a time` | **Saved preferences: works 09:00–17:00, Monday to Friday; focus blocks of 60 min with 15-min breaks.** The week view re-plans: Saturday/Sunday become *day off*, blocks are max 1 h. Open **⚙ Preferences** to show it's stored. | ~40 s |
| 10 | Type: `Mark the phone bill as done` | **Marked task #2 'Pay phone bill' as done.** It disappears from the open tasks; ★ *Start here* moves to the next task. | ~20 s |
| 11 | **Robustness (optional, 1 min)**: "It must never crash." Right-click the Ollama tray icon → **Quit Ollama**. Ask anything. | A friendly message: *Can't reach Ollama. Start the Ollama app and try again.* The task list and week view keep working. Start Ollama again from the Start menu. | instant |
| 12 | **Wrap-up**: model comparison (`model_comparison.md`: why qwen2.5:3b), the guards (see below), tests (`python -m pytest`). | — | — |

Total: about 8–10 minutes including talking.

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

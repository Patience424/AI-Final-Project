# Daybook — Daily Planner

A local daily-planner AI assistant. A local Ollama model (default
`qwen2.5:3b`) answers questions about your tasks and changes them through
tool calls; everything runs and stays on your own computer.

## Features

- **Tasks** with deadlines, details, time estimates, importance and priority,
  stored in SQLite (`data/tasks.sqlite3`).
- **Chat assistant** (Ollama tool calling) that answers "What's due today?",
  recommends one task to start with and explains why, plans your day, and
  adds, updates, completes, deletes and estimates tasks. It never invents
  tasks: all task data comes from tools.
- **AI effort estimates + explainable priority**: the model estimates minutes
  and importance as JSON; Python computes a 0–100 priority score with listed
  reasons. You can override everything.
- **Week timeline**: tasks are time-blocked around calendar events within your
  working hours, split into focus blocks, ordered by priority, with warnings
  when something can't be finished in time. Drag, resize and click to edit.
  Moving a task updates its deadline when needed: an appointment (deadline =
  planned time) moves with its block, and a task dropped after its deadline
  gets the deadline moved to the block's end. Moving work earlier keeps the deadline.
- **Deadline reminders** 24 h and 2 h before and when overdue, as Windows
  notifications (console fallback), never duplicated.
- **Memory**: working hours, work days, focus/break length and remembered
  notes, used by the planner and the assistant; chat history is kept and
  older turns are condensed.
- **Calendars**: any calendar feed link (Google, iCloud, Outlook.com), Canvas
  and Microsoft 365, read-only, plus your own events.
- **Robust for live use**: Ollama being down, malformed or text-only tool
  calls, unknown tools, bad arguments and empty lists all give a friendly
  message instead of a crash. See `demo_script.md` for the live demo.

### Agent tools

`list_tasks`, `recommend_task`, `create_timeline`, `list_calendar_events`,
`add_task`, `complete_task`, `update_task`, `delete_task`, `estimate_task`,
`update_memory`. Each has a JSON schema with descriptions; every argument is
validated in Python and errors go back to the model as text, so it can
correct itself.

Guards against a small model's mistakes (each one found while rehearsing the
demo, see `demo_script.md`):

- A task can only be changed if the user mentioned it, and its ID must match
  its title.
- An answer that *claims* a change no tool made is never shown: the model is
  asked once more, otherwise the user is told nothing changed. A successful
  change is confirmed with the tool's exact result.
- A task or plan question answered without a tool (copied from earlier
  messages) is hidden and the model is told which tool to call.
- Deadlines ("Friday 17:00"), working hours ("from 9 to 17"), durations and
  the timeline scope are taken from the user's own words and parsed by Python;
  memory only changes when the message states a preference.

**Speed and context on a CPU.** The system prompt and tool schemas (~2,000
tokens) are kept identical on every call so Ollama can cache them (re-reading
them costs ~45 s on a laptop CPU); the date/time, memory and a summary of
older messages are added to the latest message instead. The context window is
8,192 tokens (Ollama's default of 4,096 made long chats lose the tool
definitions), answers are capped at 350 tokens, and the agent runs at
temperature 0 so its behaviour is repeatable.

### Example prompts

- What do I need to do today? · What's coming up this week? · What's overdue?
- What should I start with?
- Plan my day · Make a timeline for this week · Can I finish everything in time?
- Add "write a 10-page literature review" due Friday at 17:00
- Move the cover letter to next Monday · Mark the phone bill as done
- How long will the statistics revision take? Estimate it again.
- I work from 9 to 17 on weekdays and can focus for 60 minutes at a time
- Remember that statistics is my hardest course

## Requirements

- Python 3.10 or newer
- Ollama installed and running
- A local Ollama model with tool calling (defaults to `qwen2.5:3b`)
- For Outlook sign-in, the packages in `requirements.txt`

Pull the default model if needed:

```powershell
ollama pull qwen2.5:3b
```

## Run

From this folder:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Tasks are stored in
`data/tasks.sqlite3` and remain on this device.

For a demo, run `python app.py --demo`: it uses a separate database in
`data/demo`, reset with realistic sample tasks and calendar events (dates
relative to today) on every start. Your own tasks and connected calendars are
not used or changed.

To add the same sample data to your own planner instead, run
`python seed_data.py` (remove it again with `python seed_data.py --clear`;
your own tasks are not touched).

To select another model, set `OLLAMA_MODEL` before starting the app:

```powershell
$env:OLLAMA_MODEL = "qwen2.5:7b"
python app.py
```

To change the Ollama API address, set `OLLAMA_URL` (defaults to
`http://127.0.0.1:11434`).

## Deadline reminders

While Daybook is running, a background thread checks your tasks every minute
and reminds you **24 hours before** a deadline, **2 hours before**, and when a
task becomes **overdue**. Each reminder is sent once (recorded in the
database); changing a deadline starts its reminders fresh. If several apply
at once, only the most urgent one is sent, and many reminders at the same
time are grouped into one pop-up.

Reminders appear as a Windows notification (via `plyer`), in the console,
and under **🔔 Reminders** in Daybook. Use **Send test notification** there
to check that Windows notifications work (Windows *Focus*/*Do not disturb*
can hide them; they still appear in Daybook).

## Priority and effort estimates

The work is split between the AI and Python on purpose:

- **The AI estimates.** When you add a task without a time estimate, the local
  model is asked in the background (one task at a time, the page never waits)
  for JSON: `estimated_minutes`, `importance` (1 optional … 5 critical) and a
  one-sentence `reason`. Python validates and clamps the reply (5–1440 min,
  1–5) and retries once. If Ollama is unavailable or answers with nonsense, a
  keyword guess is used instead and labelled *rough guess*. Add details to a
  task (e.g. "10 pages, graded") to get a better estimate.
- **Python decides the priority** with a transparent score from 0 to 100:

  | Part | Points |
  |---|---|
  | Urgency, from the *slack* (time left minus time the task takes) | overdue or no time left 60 · < 1 day 50 · < 2 days 40 · < 3 days 30 · < 1 week 20 · later 10 · no deadline 5 |
  | Importance | (importance − 1) × 7.5, so 0–30 (unknown counts as 3) |
  | Short tasks | ≤ 30 min +10 (quick win) · ≤ 2 h +5 |

  70+ is **High**, 40–69 **Medium**, below 40 **Low**. Every point is listed
  as a reason (hover the priority chip, or open the task), and the highest
  priority open task is marked **★ Start here**.
- **You stay in control.** Change the time, importance or priority of any
  task (click its title). Values you set are marked as yours and automatic
  estimates never overwrite them; **Estimate with AI** in the task dialog asks
  for a fresh estimate on request. A priority you set wins over the score.
  **✳ Estimate with AI** above the list estimates every task that has no AI or
  user values yet (e.g. sample data).

The assistant uses the same scores: `list_tasks` returns tasks highest
priority first with their reasons, so "Help me pick a task" recommends the
same task as the list. It can also `estimate_task` and set importance or
priority with `update_task` when you ask. The week plan keeps earliest
deadline first (that meets the most deadlines), and uses the score to break
ties and to order overdue and no-deadline tasks.

## Memory and working hours

Daybook keeps a small, local memory (in the same SQLite database):

- **Preferences** (**⚙ Preferences**, or just tell the assistant, e.g. "I work
  8:30 to 17:00 on weekdays and can focus for about an hour"): working hours,
  the days Daybook may plan work on, the longest focus block for one task, and
  the break after each block (defaults: 09:00–21:00, every day, 90-min blocks,
  15-min breaks). The week plan uses them directly: nothing is planned outside
  your hours or on days off (they're shaded "day off"), long tasks are split
  into focus blocks, and a break is left after each block.
- **Things to remember**: short notes like "Statistics is my hardest course",
  added in Preferences or by saying "remember that …" in the chat (and removed
  with "forget …" or the × button).

Both are added to the assistant's system prompt on every question, so it
knows them across conversations. The model can only change memory through
the `update_memory` tool, and Python checks each call: the user's message must
actually state a preference or ask to remember something, and a remembered
note must use the user's own words, so the model can't invent memories.
Values are validated (e.g. the day must end after it starts).

**Conversation history.** The chat survives a page reload (stored in your
browser; **New chat** clears it). With each question, the last 8 messages are
sent word for word and up to 16 older ones are condensed into one-line
summaries in the system prompt, so the model keeps the thread without
overflowing a small model's context window. The summary is made in Python,
so it costs no extra model call and can't invent anything.

## Model choice

`python compare_models.py` runs seven test prompts (reading tasks, overdue,
calendar, adding, completing and deleting a task) through the real Daybook
agent against every installed model, each on a fresh copy of the sample data,
and writes the results to [model_comparison.md](model_comparison.md).

| Model | Correct tool | Correct result | Avg. answer time (CPU only) |
|---|---|---|---|
| `qwen2.5:3b` | 6/7 | 6/7 | 66 s |
| `qwen2.5:7b` | 7/7 | 4/7 | 135 s |
| `phi3` | no tool support | 3/7 | 101 s |

`qwen2.5:3b` is the default: it was the most accurate and about twice as fast
as `qwen2.5:7b` on this computer, which has no GPU for Ollama. `qwen2.5:7b`
once deleted an unrelated "most urgent" task when asked to delete a specific
one; Daybook now blocks that in Python (a changing tool may only touch a task
the user named). `phi3` can't call tools at all, so Daybook falls back to
read-only answers for it.

## Connect calendars

Open **Connect calendars** in Daybook. Daybook only makes read requests to both
calendars. Note that a Canvas personal access token may itself allow broader
Canvas API access if exposed, depending on your institution's configuration.
Events appear in the planner, are checked before the assistant answers, and
sync on page load and every five minutes.

### Calendar feed link (personal calendars, no setup)

The simplest option, and the one to use if your school blocks app
registrations or Canvas tokens. Any calendar that offers a private iCal (.ics)
link works. Repeating events and time zones are handled.

- **Google Calendar:** Settings → your calendar → **Secret address in iCal format**.
- **Outlook.com (personal):** Settings → Calendar → Shared calendars →
  **Publish a calendar** → choose "Can view all details" → copy the **ICS** link.
- **iCloud:** in the Calendar app, share the calendar as a **Public Calendar** and
  copy the link (starts with `webcal://`).
- **Canvas:** open **Calendar** and click **Calendar Feed** (bottom right).

Paste the link into **Calendar feed link** in Daybook and choose **Connect
calendar feed**. Anyone with the link can see your events, so Daybook encrypts
it on this device and never sends it to Ollama.

### Canvas · Thomas More

1. Sign in to [Thomas More Canvas](https://thomasmore.instructure.com).
2. Open **Account → Settings** and create a new **Approved Integration** access
   token. Copy it once.
3. In Daybook, open **Connect calendars**, paste the token into the Canvas
   field, and choose **Connect Canvas**.

Daybook validates the token against the Canvas calendar API before saving it.

### Microsoft 365 Outlook

Microsoft requires the user to approve calendar access for a public client app.
Create one in the [Microsoft Entra admin center](https://entra.microsoft.com/):

1. Go to **Identity → Applications → App registrations → New registration**.
   Register the app for accounts in this organizational directory.
2. Under **Authentication**, enable **Allow public client flows**. A client
   secret and redirect URI are not needed.
3. Under **API permissions**, add the Microsoft Graph **delegated**
   `Calendars.ReadBasic` permission. Your school may require an administrator to
   approve consent.
4. Copy the app's **Application (client) ID** into Daybook and choose **Save
   app ID**.
5. Choose **Sign in to Outlook**, open Microsoft's verification page, enter
   the one-time code, and approve the read-only request with your school
   account.

Credentials and the Microsoft token cache are encrypted for your Windows user
with Windows Data Protection (DPAPI), rather than stored in the task database.
The Canvas token is never sent to Ollama; only calendar event details needed
for planning are included in the local AI prompt. Use **Disconnect** in the
calendar settings to remove a provider's saved credentials and synced events.

## Tests

Run the tests with pytest (or `python -m unittest discover -s tests`, which
runs the same tests without installing anything):

```powershell
python -m pytest
```

They cover storage and date parsing (`test_planner.py`, `test_agent.py`),
priority scoring and estimates (`test_priority.py`), timeline generation
(`test_scheduler.py`), reminders, memory and calendars. The agent tests use a
fake Ollama client that replays scripted replies (including malformed tool
calls and errors), so they run in seconds without Ollama.

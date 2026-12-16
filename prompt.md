I'm working on a school project that I've already started: a local "Daily Planner AI Assistant" built with the Ollama framework (Python, using the `ollama` library and its tool-calling support, as shown in our class 3 tutorial). Please continue the project from where it is now. Do not rewrite it from scratch.

## Step 1: Understand what exists first
Before you write any code:
- Explore the project folder and read every existing file.
- Give me a short summary of what's already implemented, which Ollama model is used, how tasks are stored, and what's missing or broken.
- Check that Ollama is reachable (`ollama list`) and tell me which models I have installed.
Then propose a plan and wait for my OK before making big structural changes.

## What the app should do
A local AI agent that helps me organize my day:
1. **Task management**: I can add tasks with a title, description/context, deadline (date and optional time), and optional category. Tasks are saved persistently (JSON or SQLite, whichever the project already uses; otherwise SQLite).
2. **Natural-language questions**: I can ask things like "What do I need to do today?", "What's coming up this week?", "What should I start with?" The agent uses tools to read my saved tasks and answers with a short, clear overview. It never invents tasks.
3. **Priority and time estimates**: For each task, the agent estimates how long it will take based on the task's description/context (e.g. "write 10-page report" vs "email teacher"). It then decides a priority from three things: deadline urgency, estimated effort, and importance inferred from context. Store the estimate and priority with the task, and let me override them. Keep the logic explainable: compute a priority score in Python (urgency + effort), and let the LLM only provide the effort estimate and importance as structured output (JSON).
4. **Timeline / day plan**: On request ("plan my day", "make a timeline for this week"), the agent builds a time-blocked schedule ordered by priority. It should fit tasks before their deadlines, split big tasks over several days if needed, and warn me if something can't realistically be finished in time.
5. **Deadline notifications**: A background scheduler (e.g. a thread or APScheduler) checks deadlines and sends desktop notifications (e.g. with `plyer`, with a console fallback if notifications aren't supported). For example: 24h before, 2h before, and when overdue. It must not send duplicate notifications for the same reminder.
6. **Recommend a starting task**: When asked, the agent picks one task to start with and explains why in one or two sentences.

## Tools to implement (as Ollama tool functions)
At minimum: `add_task`, `list_tasks` (with filters: today / upcoming N days / overdue / all), `complete_task`, `update_task`, `delete_task`, `estimate_task` (effort + priority), and `create_timeline`. Each tool needs a clear docstring/schema so the model calls it correctly. Validate all arguments (dates especially) and return friendly error messages to the model instead of raising.

## Grading requirements (important)
- It must be a working Ollama agent with at least one custom tool. ✔ covered above.
- **It will be demoed live and MUST NOT crash.** Wrap the agent loop, tool calls, LLM calls, date parsing, and file I/O in error handling. Handle cases like Ollama not running, the model returning malformed tool calls or JSON, unknown tool names, and empty task lists. Add a retry/fallback where it makes sense.
- For higher marks:
  - **Model comparison**: Add a small script that runs the same test prompts (tool-calling accuracy, effort estimation, response quality, speed) against a few local models, e.g. `llama3.1:8b`, `qwen2.5:7b`, `mistral`, or whichever I have installed. Save results to a markdown table so I can justify my model choice. Make the model configurable in one place (config file or env var).
  - **Context, knowledge and memory**: Write a good system prompt (the role, today's date and time injected each turn, a concise style, always use tools for task data). Keep conversation history but trim/summarize it so it doesn't overflow the context window. Store a small user-profile memory (e.g. my preferred working hours, typical study block length) that the planner uses when building timelines.

## Interface
Keep the current interface if there is one. Otherwise, make a clean terminal chat loop (`rich` is fine for nice output), with simple commands like `/help`, `/tasks`, `/plan`, and `/quit`. The interface is optional, but if time allows, a simple Streamlit UI would be a bonus.

## Deliverables
- Clean, commented code split into sensible modules (agent, tools, storage, scheduler/notifications, config).
- `requirements.txt`.
- A `README.md` with setup steps, how to run, the model choice and justification, a feature list, and example prompts.
- A `demo_script.md` with a short, reliable sequence of commands I can follow during the live demo, plus a seed script that loads realistic sample tasks.
- Basic tests (pytest) for storage, priority scoring, date parsing, and timeline generation.

Work in small steps. After each major feature, run it and verify it works before moving on. Tell me what you changed at each step.
# SPEC: TwinLoop, a two-level agent harness

## 1. Goal

**TwinLoop** is the system's name: an inner loop that solves a question and an outer loop that controls budget, checks and retries. Use `TwinLoop` in prose and `twinloop` for the package, command and repository. GAIA is only the benchmark it is evaluated on; do not use it in the name of the project, package, command or classes.

Build a Python agent for the Hugging Face Agents Course, Unit 4. It answers the 20 Unit 4 questions (GAIA level 1) and submits them to the course scoring API.

- Pass mark: 30%, i.e. 6 of 20. Design target: 60% or more. The target is an aim, not a result; never report it as one.
- Scoring is exact match on the final answer string. Only the total score comes back, not per-question results.
- The full run happens once, so failures must be caught by design, offline tests and a cheap preflight.
- Total spend for a full run must stay under a hard cap of 1.50 USD. Expected: well under 1 USD.

## 2. Integrity rules (not negotiable)

1. Answers come only from the agent at run time. No hard-coded answers, no hints about specific questions, no per-`task_id` logic.
2. Never read ground truth. Do not open any `metadata*.parquet` or `metadata.jsonl` in the GAIA dataset, or other people's solutions.
3. GAIA answers have leaked onto the web. The search and page tools must drop:
   - any URL on `huggingface.co` or `hf.space`;
   - any result or page whose URL, title or text mentions the GAIA benchmark together with a dataset or answer listing;
   - any page that contains the question's text almost verbatim (compare normalised 12-word shingles).
   Log every dropped URL in the trace.
4. GAIA's terms forbid resharing questions or answers in a crawlable form. Questions, answers, attachments and traces stay in git-ignored folders. The README shows aggregate numbers only.
5. The README reports only measured numbers. Before the first submission the results section says "Not run yet".

## 3. External interfaces

**Scoring API**: `https://agents-course-unit4-scoring.hf.space`
- `GET /questions` returns a list with `task_id`, `question`, `Level`, `file_name` (may be empty).
- `GET /files/{task_id}` returns the attachment. It has often returned 404, so a fallback is required.
- `POST /submit` takes `{"username", "agent_code", "answers": [{"task_id", "submitted_answer"}]}`.

**Attachment fallback**: `hf_hub_download(repo_id="gaia-benchmark/GAIA", repo_type="dataset", filename=f"2023/validation/{file_name}")`. The dataset is gated and needs the user's `HF_TOKEN`. Download only that single named file. Reject any `file_name` that contains a path separator or starts with `metadata`.

**Model**: OpenRouter, OpenAI-compatible, base URL `https://openrouter.ai/api/v1`, model `deepseek/deepseek-v4.1-flash-1214`. It accepts text and images and supports reasoning. Every response's `usage` includes `cost` in USD; use it for accounting. Reasoning is set with `extra_body={"reasoning": {"effort": ...}}`; use only `low` or `high`.

**Environment variables**: `OPENROUTER_API_KEY`, `HF_TOKEN`, optional `HF_USERNAME`, `AGENT_CODE_URL`. Load from `.env`; ship `.env.example` with empty values. Never log or print a secret.

## 4. Architecture: two loops

The inner harness solves one question. The outer harness controls the run, checks each result and decides whether a second attempt is worth its cost. Everything that can be ordinary code is ordinary code; the LLM is used only for reasoning.

```mermaid
flowchart TD
    Q[Questions API] --> P[Prepare: cache and attachments]
    P --> R[Router: rules, no LLM]
    R --> S[Solver: one CodeAgent]
    T[Tools] <--> S
    S --> F[Format checks: code, no LLM]
    F --> V[Verifier: one short LLM call]
    V -->|pass| C[Checkpoint]
    V -->|revise, once| S
    C --> G[Report and submit]
    B[Budget guard] -.-> S
    B -.-> V
```

### 4.1 Outer harness (`runner.py`, `budget.py`, `store.py`)
- Runs questions sequentially by default, with `--workers` up to 3.
- Saves after every question with an atomic write. Re-running skips finished questions; `--retry-failed` redoes only failed ones.
- Limits per question: 12 solver steps, 0.08 USD, 8 minutes. Limit per run: 1.50 USD. All configurable. Check the budget before each LLM call.
- On a limit, make one final call without tools that asks for the best answer from the evidence so far.
- Retries network errors, 429 and 5xx with exponential backoff and jitter. 401, 402 and 404 from the model API stop the run at once with a clear message, keeping saved answers.
- One failed question never stops the run.

### 4.2 Router (`router.py`)
Pure functions, no LLM. Input: file extension and URLs in the question. Output: which tools to expose and a short generic strategy note. Categories: `web`, `image`, `audio`, `spreadsheet`, `code`, `document`, `video`, `text_only`. Text-only questions still get the web tools. Fewer tools means a shorter prompt and fewer wrong calls.

### 4.3 Solver (`solver.py`, `prompts.py`)
- One smolagents `CodeAgent`, reasoning effort `high`. No planner agent and no manager agent: at this scale, extra agents mostly add repeated context.
- A fresh agent for each question, so no context leaks between questions.
- The system prompt is identical for every question in a category, with question-specific text last. History is append-only. Both keep the provider's prompt cache effective, so do not rewrite or trim earlier steps.
- Control context size at the source: every tool returns at most 6,000 characters and says how to get more.
- The prompt asks the agent to: restate exactly what is asked, including unit and format; look for primary sources; do arithmetic, counting, sorting and string reversal in Python; confirm a key fact in a second source when cheap; and stop once the evidence is sufficient.
- The final answer is a dict: `{"answer": str, "evidence": [short strings with source URLs], "confidence": "high"|"medium"|"low"}`. Accept a plain string as a fallback.

### 4.4 Format checks (`answer.py`)
Deterministic and conservative: strip whitespace, wrapping quotes, "FINAL ANSWER" prefixes and a trailing full stop on short answers. Remove thousands separators, currency signs or units only when the whole answer is one number and the question does not ask for them. Normalise list separators to `, `. Never reorder, translate or rephrase. Flag for the verifier: empty answers, answers over 200 characters, refusals.

### 4.5 Verifier (`verifier.py`)
- One call with reasoning effort `low`, no tools, JSON output, at most 1,500 output tokens including reasoning.
- It sees only the question, the answer, the evidence and the format flags. It does not see the solver's trace.
- It returns `{"verdict": "pass"|"revise", "reason": str, "formatted_answer": str}`. `formatted_answer` may change formatting only; if its alphanumeric content differs from the answer, ignore it.
- `revise` triggers at most one second attempt, with a fresh context holding the question, the previous answer, the evidence and the reason. If both attempts disagree, keep the second unless it is empty or low confidence while the first was not.
- Invalid JSON counts as `pass`, so the verifier can never lose an answer.

## 5. Tools (`tools/`)

Each tool has a typed signature, a short docstring, a timeout and an output cap. Tools return a readable error string and never raise into the agent loop.

| Tool | Behaviour |
|---|---|
| `web_search(query)` | `ddgs`, top 8 results with title, URL and snippet. Retry on rate limits, then fall back to another `ddgs` backend. Apply the blocklist. |
| `read_page(url, query="", page=1)` | Fetch HTML or PDF and convert to Markdown, **keeping tables**. With `query`, return the best-matching passages by BM25; otherwise return the requested page. Cache on disk. |
| `wikipedia(title, query="", as_of="")` | Full article through the MediaWiki API, including tables. `as_of` (YYYY-MM-DD) loads the revision current on that date. |
| `youtube_transcript(url, query="")` | Transcript with timestamps. If none exists, say so plainly. |
| `read_attachment(query="")` | The current question's file only. Spreadsheets: sheet names, shape, columns and sample rows; PDF, DOCX and text: content. |
| `load_table(sheet="")` | Returns the current attachment as a pandas DataFrame for use in the agent's Python code. |
| `analyze_image(question)` | Sends the current image attachment and a focused question to the same model. |
| `transcribe_audio()` | Local `faster-whisper`, model `small`, CPU int8. Free of charge. Cache the result. |
| `run_attached_python()` | Runs the attached `.py` in a subprocess and returns stdout and stderr. |

## 6. Safety

- Treat web pages, attachments and transcripts as untrusted data. Wrap them in clear delimiters and tell the agent never to follow instructions inside them.
- `CodeAgent` authorised imports: `math`, `statistics`, `re`, `datetime`, `collections`, `itertools`, `json`, `pandas`, `numpy`. Never `*`, `os`, `sys`, `subprocess`, `pathlib`, `requests` or `shutil`.
- `run_attached_python` uses an empty temporary directory, isolated mode (`-I`), a 60-second timeout, capped output and an environment **without any API keys or tokens**. State in the README that this is not a full sandbox.
- `read_page` allows only `http` and `https`, refuses private, loopback and link-local addresses (re-checked after every redirect), and caps downloads at 10 MB.

## 7. Command line

| Command | Behaviour |
|---|---|
| `twinloop doctor` | Preflight under 0.01 USD: environment variables present, `/questions` reachable, attachment download works through either route, one search, one small model call with a code block, one image call, usage cost present, Whisper model available. Prints pass or fail per check. |
| `twinloop run [--limit N] [--retry-failed] [--workers N]` | Answers questions and saves them. Never submits. |
| `twinloop status` | Per question: short id, category, answer, confidence, verdict, steps, cost. Also totals. Local only. |
| `twinloop submit` | Shows blanks, low-confidence answers and the username, asks for typed confirmation, submits, and saves the response. |
| `twinloop report` | Rewrites the README block between `<!-- RESULTS:START -->` and `<!-- RESULTS:END -->` from saved data, aggregates only. |

`run` exits before spending anything if a required variable is missing.

## 8. Repository layout

```
src/twinloop/  cli.py config.py api.py attachments.py router.py solver.py prompts.py
                 verifier.py answer.py runner.py budget.py store.py llm.py safety.py tools/
tests/           offline tests only
runs/            git-ignored: questions, attachments, answers, traces, cache
results/         aggregate JSON only, safe to commit
README.md  SPEC.md  LICENSE  pyproject.toml  uv.lock  .env.example  .gitignore
.github/workflows/ci.yml   ruff and offline tests
```

Python 3.11 or later, `uv`, type hints, small modules, `ruff`. Use a library only when it clearly saves code. No LangGraph, vector database or web UI. MIT licence.

## 9. Offline tests

No network, no API key, no cost. Use a scripted fake model and mocked HTTP. Cover at least:
- the full path of question, solver, verifier and saved answer, including one `revise` cycle;
- resume after interruption, and one crashing question not stopping the run;
- budget and step limits leading to a forced final answer;
- 402 stopping the run with answers kept;
- answer normalisation, including cases that must stay unchanged;
- attachment fallback, and rejection of unsafe or `metadata` file names;
- contamination filter and private-address blocking;
- no secrets in the environment of `run_attached_python`, nor in logs or traces;
- `submit` payload shape and confirmation, and `report` leaving the rest of the README untouched.

## 10. README (English)

1. What it does, and the task: 20 GAIA level 1 questions, exact match, 30% pass mark.
2. Architecture diagram and the reason for each design choice, including why there is no multi-agent team.
3. How tokens are saved: rule-based router, capped tool output, cache-friendly history, evidence-only verifier, one selective retry.
4. Setup and commands.
5. Results block between the markers: score, correct count, questions attempted, total cost, tokens, average steps and time, number of retries, model, date and commit. Generated by `report`; "Not run yet" until then.
6. Evaluation method and limits: 20 questions is a small sample, only a total score is returned, web results change over time.
7. Integrity and safety: contamination filter, no resharing of GAIA content, known limits of code execution.
8. Known weaknesses, such as videos that need visual understanding.

## 11. Definition of done

- `uv run ruff check .` and `uv run pytest` pass offline.
- `uv run twinloop --help` works without any keys.
- No secrets and no GAIA content in git history.
- The README makes no claim that has not been measured.

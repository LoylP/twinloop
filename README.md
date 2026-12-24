# TwinLoop

TwinLoop is a question-answering agent built as two loops. An inner loop solves one question with
tools. An outer loop controls the budget, checks each answer and decides whether a second attempt
is worth its cost.

It was built for Unit 4 of the Hugging Face Agents Course. The task is 20 GAIA level 1 questions,
graded by exact match on the final answer string. The pass mark is 30%, or 6 of 20.

## Results

<!-- RESULTS:START -->
| Measure | Value |
| --- | --- |
| Score | 85.0% |
| Correct answers | 17 |
| Questions attempted | 20 of 20 |
| Total cost (preflight and retries included) | 0.1135 USD |
| Tokens | 887,818 in (402,284 cached), 341,699 out |
| Average steps per question | 8.4 |
| Average time per question | 80.2 s |
| Second attempts | 0 |
| Model | deepseek/deepseek-v4.1-flash-1214 |
| Date | 2026-12-24 |
| Commit | 19898e4 |
<!-- RESULTS:END -->

`twinloop report` generates this block from saved data. It contains aggregate numbers only.

Read these numbers with the following notes, which the generated table cannot show:

- **One submission was made.** The score is not the best of several tries.
- **The harness was fixed during the run.** The first three questions were answered by earlier
  commits than the one in the table. One image question was run again by hand after harness bugs
  spoiled its first answer. "Second attempts" counts only retries requested by the verifier.
- **Web search was mostly unavailable.** 45 of 56 searches failed because the free search engines
  rate-limited or refused the requests. A run with working search may score differently.
- **Half of the questions (10 of 20) hit the 12-step limit** and gave a forced final answer.

## Architecture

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

| Choice | Reason |
| --- | --- |
| One solver, no multi-agent team | At this scale, a planner or manager mostly repeats context that one agent already has. |
| `CodeAgent` from smolagents | Counting, sorting and table work happen in Python instead of in the model's head. |
| Rules for routing and formatting | They are free, predictable and easy to test. |
| A verifier that sees only the evidence | It is not anchored on the solver's reasoning, and the call is short. |
| At most one second attempt | It gives a doubtful answer another chance at a bounded cost. |
| Save after every question | An interrupted run resumes without paying twice for finished questions. |
| Money reserved before every call | Checking only what was already spent would let calls in flight pass the cap. |

Default limits are 12 solver steps per attempt, and 0.08 USD and 8 minutes per question including
both attempts. The run limit is 1.50 USD and counts every session in `runs/`, including preflight
and retries. At a limit, the solver makes one last call without tools to give its best answer.
Running code cannot be interrupted, so a question can end somewhat after its 8 minutes.

## How tokens are saved

- The router exposes only the tools that fit the kind of question.
- Every text tool returns at most 6,000 characters and says how to get more.
- The system prompt is the same for a whole category and history is append-only, so the provider
  can reuse its prompt cache.
- The verifier receives the question, answer, evidence and format flags, not the solver's trace.
- Only answers with a concrete objection get a second attempt.

## Setup

You need [uv](https://docs.astral.sh/uv/), an OpenRouter key, and a Hugging Face token whose
account has accepted the terms of the gated GAIA dataset.

```bash
uv sync
cp .env.example .env   # then fill in the values
uv run twinloop doctor
```

| Command | What it does |
| --- | --- |
| `twinloop doctor` | Checks keys, APIs, search, model, image input and speech model for under 0.01 USD. The first use downloads the Whisper model. |
| `twinloop run [--limit N] [--retry-failed] [--workers N]` | Answers questions and saves them. It never submits. |
| `twinloop status` | Shows saved answers, verdicts, steps and cost. Local only. |
| `twinloop submit` | Shows blanks and low-confidence answers, asks for typed confirmation, then submits. |
| `twinloop report` | Updates the results block above. |

Start each command with `uv run`. A sleeping computer pauses the run, so on macOS keep the lid open
and use `caffeinate -i uv run twinloop run`. Optional limits are listed in `.env.example`.

Offline checks need no key and no network:

```bash
uv run ruff check .
uv run pytest
```

## Evaluation method and limits

- The score comes from the course scoring API after one submission of all saved answers.
- 20 questions is a small sample: one question is worth 5 points.
- The API returns only a total, so the results do not show which answers were wrong.
- Search results and web pages change, so a later run may give different answers.

## Integrity

- Answers come only from the agent at run time. The code has no answers, hints or logic for
  specific questions.
- Search, page and Wikipedia results are dropped when they are on `huggingface.co` or `hf.space`,
  discuss the GAIA benchmark together with its data, or contain at least half of the question's
  12-word sequences. Every dropped URL is logged in the trace. A paraphrased leak on another site
  could still pass.
- The dataset's metadata files are never requested; attachment names that point to them are refused.
- Questions, answers, attachments and traces stay in `runs/`, which git ignores.

## Safety limits

- **This is not a full sandbox.** An attached Python script runs in an empty temporary folder, in
  isolated mode, for at most 60 seconds, without keys in its environment. It still has the
  permissions of your user account, including network access and readable files such as `.env`.
  Use a container or a separate account if that matters to you.
- The agent's own code runs in the smolagents interpreter with a short list of allowed imports.
  File and network functions of pandas and numpy are blocked by name. This stops ordinary misuse,
  not a determined attacker.
- Outside text is wrapped in delimiters and the agent is told not to follow instructions in it.
  This lowers the risk of prompt injection but does not remove it.
- Page downloads refuse private, loopback and link-local addresses, also after redirects.

## Known weaknesses

Observed in the scored run:

- **Search is the weakest part.** It depends on free engines through `ddgs`. A failed search tries
  up to four times in quick succession, which uses up steps and makes rate limiting more likely.
- **The verifier rarely objects.** It passed 19 of 20 answers and asked for no second attempt. At
  least one passed answer had evidence that did not support it. The verifier trusts what the solver
  writes as evidence and cannot check it.
- **The verifier can run out of tokens.** Once, reasoning used all 1,500 output tokens, so there was
  no verdict and the answer passed by default.
- **Reported confidence is not calibrated.** It is the model's own estimate, and it can be "medium"
  for an answer that is close to a guess.
- **The solver keeps looking after it has enough.** Several forced answers already had good evidence
  some steps earlier.
- **The model sometimes breaks the code format** with empty replies or its own tool-call syntax.
  The harness recovers, but each case costs a step.
- **Deep calculation is slow.** The restricted interpreter caps the number of operations, so
  game-tree search and similar work does not finish.

By design:

- Videos are read through their transcript. Questions about what is visible in a video may fail.
- Pages that need JavaScript or a login, and sites that refuse automated readers, cannot be read.
- Cell colours, charts and formulas in spreadsheets are not visible to the agent.
- Archives, presentations and some other attachment types are not supported.
- Limits do not count time while the computer sleeps, and running code cannot be interrupted.
- Two `twinloop run` processes in the same folder are not coordinated: they can repeat work and
  overwrite each other's spending record. Use `--workers` instead.

## Next steps

Suggestions for anyone who wants to continue, roughly by expected value. None of them is implemented
or measured yet.

| Problem | Suggested direction | Where |
| --- | --- | --- |
| Search is rate-limited | Space out queries, cache results and stop retrying an engine that refuses. Fall back to the official Wikipedia search API. For dependable results, use a search API with a key and count its cost in the budget. | `tools/web.py` |
| Evidence is not checked | Compare each cited URL with the pages the trace shows were read, in plain code, and flag the rest for the verifier. | `answer.py`, `verifier.py` |
| Verifier runs out of tokens | Raise the limit, or retry once when the reply ends for length. | `verifier.py` |
| Answers are forced at the step limit | Tell the agent how many steps are left, and ask it to finish when the evidence is sufficient. | `solver.py`, `prompts.py` |
| Heavy calculation | Run agent code in a container with real Python and a hard timeout. This would also give proper isolation. | `safety.py` |
| Visual video questions | Sample frames and send them to the image model, within the terms of the video site. | `tools/` |
| Limited file types | Add readers for presentations and archives, and expose cell colours and formulas. | `tools/files.py` |
| Small sample | Test changes on a separate set of questions, repeat runs and report the spread. Do not tune on these 20 questions or use repeated submissions to find out which answers are right. | new evaluation script |

## Licence

MIT. See [LICENSE](LICENSE).

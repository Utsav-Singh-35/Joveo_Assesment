# Talent Market Scout Agent

**Live demo: https://utsav-joveo.streamlit.app/**

A human-in-the-loop AI agent built with **LangGraph** and **LangChain**. It takes a hiring request
("Data Analyst, Bangalore"), asks the user for anything it needs, fetches real job postings from the
**Adzuna** API, and writes a structured market brief (JSON and Markdown): how many jobs are open,
what they pay, which skills employers want, and how hard the role will be to hire.

## How it works

```mermaid
flowchart TD
    S((START)) --> LM[load_memory: LangGraph Store] --> A[intake: parse request]
    A -->|clear| P[plan_search]
    A -->|ambiguous| C[["clarify: interrupt() asks 1-3 questions"]]
    C --> AA[apply_answers]
    AA -->|still unusable, max 2 rounds| C
    AA --> P
    P -->|review_plan on| AP[["approve_plan: interrupt()"]]
    P --> F
    AP --> F[fetch_postings: model calls search_jobs tool]
    F -->|too few, retries left| B[broaden_search]
    B --> F
    F -->|enough, or 2 retries used| PA[prepare_analysis]
    PA -->|Send x N batches| AB[analyze_batch]
    AB --> AG[aggregate: all numbers computed in code]
    AG --> W[write_brief: structured output]
    W --> M[save_memory: LangGraph Store]
    M --> E((END))
```

The two required decisions are conditional edges: `route_after_intake` (clarify or skip) and
`enough_postings` (analyse or broaden, at most twice). The pause uses `interrupt()` and resumes with
`Command(resume=...)` on the same `thread_id`, backed by a `MemorySaver` checkpointer.

### Design choices

- **Numbers come from code, words come from the model.** Counts, salary median and quartiles,
  employer rankings and skill shares are computed in `analysis.py`. The LLM extracts skills per
  posting and phrases findings. Each insight must cite a computed *fact*; the posting count and
  confidence tag are copied from that fact, never written by the model. Any summary, insight or
  outlook reason containing a number that is not in the facts is replaced by a templated version.
- **Tool calling:** `search_jobs` is a `@tool` bound to the model. The model picks title variants
  and page counts. The plan's country is enforced in code. If the model makes no tool calls, the
  node falls back to fetching the plan's titles directly.
- **Parallel analysis:** postings are split into batches of 40 and analysed in parallel with `Send`;
  results merge through an `operator.add` reducer. A failed batch is recorded as a warning and the
  rest continue.
- **Structured output:** every LLM call goes through `llm.structured()`: Pydantic schema, validation,
  up to 3 attempts with the validation error fed back, then an optional fallback model
  (`FALLBACK_LLM_MODEL`).
- **Long-term memory:** a LangGraph `Store` (SQLite file, `.cache/memory.sqlite`) remembers a user's
  market (country) and currency across runs and threads. It fills gaps only, for example resolving
  "Hyderabad" to India without asking, and always records that as an assumption in the brief. It never
  overrides what the user stated. It is keyed by a name (`--user` on the CLI, a sidebar box in the UI);
  with no name nothing is read or written. `--forget` (CLI) or "Forget me" (UI) erases it.
- **State is plain dicts** (validated by Pydantic at node boundaries) because the checkpointer is
  deprecating Pydantic objects in saved state. Each field is documented in `talent_scout/state.py`.

### Confidence tags

| Tag | Rule |
|---|---|
| High | 30 or more postings behind the claim |
| Medium | 10 to 29 postings |
| Low | fewer than 10 postings |

Salary claims are limited further: if under 25% of postings disclose pay, drop one level (people who
disclose pay are not a random sample); if the middle 50% is wide (p75/p25 above 2), cap at Medium.
Thresholds live in `config.py`.

### Salary handling

Adzuna's own *predicted* salaries are excluded (they are estimates, not what the employer said).
Mid-point of min and max is used; values that look hourly are annualised (x2080); implausible values
are dropped and counted. Everything is reported in the country's currency per year. Requests for
another currency are noted as an assumption, because no FX conversion is done.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
```

Fill in `.env`:

- `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`: free at https://developer.adzuna.com/
- `LLM_MODEL` (default `google_genai:gemini-3.5-flash-lite`) and the matching key (`GOOGLE_API_KEY` from Google AI Studio, or `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`)

Adzuna keys start with a small test quota (25 calls). Each page of results is one call, so the agent
fetches one page per title by default and caches responses in `.cache/` for 24 hours. Re-running
the same request costs no quota.

## Run

Command line (asks its questions in the terminal):

```bash
python -m talent_scout "Data Analyst, Bangalore" --out samples/data_analyst_bangalore
python -m talent_scout "Engineer, Texas" --out samples/engineer_texas
python -m talent_scout "Data Analyst, Bangalore" --review-plan     # second pause: approve/edit plan
python -m talent_scout "Data Analyst, Hyderabad" --user ana          # remembers your market (default user: "default")
python -m talent_scout "..." --no-memory                             # read and write nothing
python -m talent_scout "..." --forget                                # erase remembered preferences first
```

Web UI (shows the pause as a form and resumes the same thread):

```bash
streamlit run app.py
```

`--out` writes `brief.json`, `brief.md`, `questions.json` and `evidence.json` (the postings behind
the numbers, with links).

## Deploy (Streamlit Community Cloud)

1. Push the repo to GitHub (it must be public for the free tier).
2. Go to https://share.streamlit.io, sign in with GitHub, and choose **Create app**. Pick this repo,
   branch `main`, main file `app.py`.
3. Under **Advanced settings > Secrets**, paste (TOML format):

   ```toml
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   GOOGLE_API_KEY = "..."
   LLM_MODEL = "google_genai:gemini-3.5-flash-lite"
   APP_PASSWORD = "choose-an-access-code"
   ```

4. Deploy. Top-level secrets are exposed to the app as environment variables, which is what
   `config.py` reads. Never put real keys in the repo.

`APP_PASSWORD` gates the UI so strangers cannot spend your LLM and Adzuna quota. The container disk
is temporary, so the response cache resets on restart, and paused runs live in memory only.

## Tests

```bash
python -m pytest -q
```

The 68 tests need no keys and no network (a local server stands in for the jobs API). They cover dedupe,
relevance, salary and skill normalisation, confidence thresholds, the pause and resume on one thread,
the two-retry broadening loop, 260-posting parallel batching and the posting cap, failed batches,
real HTTP 429/5xx/timeout handling, LLM retry and fallback-model switching, the web UI (both pauses,
access code, memory sidebar), and long-term memory (SQLite persistence, user isolation, no override).

## Project layout

```
talent_scout/
  state.py      graph state, field by field
  schemas.py    Pydantic models (LLM outputs, postings, stats, brief)
  nodes.py      graph nodes and routing functions
  graph.py      StateGraph wiring
  analysis.py   dedupe, relevance, salary, skills, stats, facts, confidence (pure code)
  brief.py      merges LLM wording with computed facts, grounding checks
  adzuna.py     Adzuna client: paging, retry/backoff, defensive parsing
  tools.py      the search_jobs @tool
  llm.py        model creation, structured output retries, fallback model
  prompts.py    all prompts
  memory.py     long-term memory: preferences in a LangGraph Store (SQLite)
  runner.py     start / pause / resume helper used by CLI and UI
app.py          Streamlit UI
tests/
```

## Known limitations

- Adzuna returns a **truncated description snippet** (a few hundred characters), so skill counts
  undercount skills that appear later in a posting.
- **Hiring outlook is a demand-side judgement.** Adzuna has no candidate-supply data; the model
  reasons from posting volume, recency, employers and skill requirements, and the reason says so.
- Relevance is a title-token filter plus an LLM check, so unusual titles can be missed or let through.
- Duplicate detection uses id and (title, company, location); the same ad reposted with a edited
  title survives.
- Salary data is sparse for many markets; with few disclosed salaries the band is marked Low/Medium.
- `MemorySaver` keeps paused runs in memory only. A server restart loses them. Long-term memory is a
  local SQLite file, so on a host with a temporary disk (Streamlit Cloud) it resets on redeploy.
- The over-200-postings path is tested against a fake API; my largest live run was 100 postings.
- Not every country is supported: only Adzuna's (at, au, be, br, ca, ch, de, es, fr, gb, in, it,
  mx, nl, nz, pl, sg, us, za).

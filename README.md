<div align="center">

# 🔎 Talent Market Scout

### An AI agent that turns a hiring request into an evidence-backed talent market brief

**Ask it for "Engineer, Texas". It asks you what you mean, reads real job postings, and shows its working.**

Built with **LangGraph** and **LangChain** for the Joveo AI Enablement Intern technical assessment

<p>
<a href="https://utsav-joveo.streamlit.app/"><img src="https://img.shields.io/badge/Try%20it%20live-utsav--joveo.streamlit.app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Try it live" /></a>
</p>
<p>
<img src="https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C?style=flat-square" alt="LangGraph StateGraph" />
<img src="https://img.shields.io/badge/LangChain-tools%20%2B%20structured%20output-1C3C3C?style=flat-square" alt="LangChain" />
<img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
<img src="https://img.shields.io/badge/LLM-Gemini-4285F4?style=flat-square&logo=googlegemini&logoColor=white" alt="Gemini" />
<img src="https://img.shields.io/badge/Jobs%20data-Adzuna%20API-0B7285?style=flat-square" alt="Adzuna" />
<img src="https://img.shields.io/badge/Pydantic-v2-E92063?style=flat-square&logo=pydantic&logoColor=white" alt="Pydantic" />
<img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
<img src="https://img.shields.io/badge/tests-68%20passing-2E7D4F?style=flat-square" alt="68 tests passing" />
</p>

[**Try it in two minutes**](#-try-it-in-two-minutes) · [**How it works**](#-how-it-works) · [**See it in action**](#-see-it-in-action) · [**Design decisions**](#-design-decisions-that-matter) · [**Requirements map**](#-requirements-and-where-they-live) · [**Architecture**](#-architecture) · [**Limitations**](#-honest-limitations) · [**For developers**](#-for-developers)

<br />

<img src="assets/screenshots/02-clarify-pause.png" alt="The agent pauses and asks two clarifying questions for the request 'Engineer, Texas'" width="100%" />

</div>

---

## 🎮 Try it in two minutes

Open **https://utsav-joveo.streamlit.app/**. Nothing to install and no sign-up.

1. Type **`Data Analyst, Bangalore`** and press **Build brief**. The request is clear, so the agent goes straight through and returns a brief in about a minute.
2. Now type **`Engineer, Texas`**. "Engineer" could be software, civil or mechanical, and "Texas" could be the state or one city, so the run **pauses and asks you 2 questions**. Answer them (for example *Software engineer* and *Austin*) and the same run resumes.
3. Tick **Let me review the search plan** to get the **second pause**: the agent shows its search plan as editable JSON before it spends any API calls.
4. Type a name in the **Memory** sidebar. The agent remembers your market and currency between runs, so a later "Data Analyst, Hyderabad" doesn't ask *India or Pakistan?* again.

Two finished runs are in [`samples/`](samples): [`data_analyst_bangalore`](samples/data_analyst_bangalore) (clear, no pause) and [`engineer_texas`](samples/engineer_texas) (ambiguous, with the questions it asked).

## 🧩 The problem

Joveo helps employers hire faster. Every campaign starts with the same questions: *how competitive is this role here, what should we pay, and which skills should the job ad lead with?* A customer success manager answers these by hand.

<table>
<tr>
<td width="33%" valign="top">

### ⏱️ Hours per role
Searching job boards, copying numbers into a sheet and writing it up takes hours for every role and location.

</td>
<td width="33%" valign="top">

### 🔍 Numbers nobody can check
A summary without its postings can't be trusted. The client asks "where did 47 come from?" and nobody can show them.

</td>
<td width="33%" valign="top">

### 🎲 Guessing at vague requests
"Engineer, Texas" means many different searches. A tool that silently picks one gives a confident answer to the wrong question.

</td>
</tr>
</table>

## 💡 The solution

**Talent Market Scout** is an agent a CSM could hand to a client:

- 🙋 **it asks before it guesses.** If the request is ambiguous, the graph pauses with 1–3 specific questions and resumes from the same point with your answers.
- 🧮 **the numbers come from code, the words come from the model.** Counts, salary quartiles and skill shares are computed in Python from real postings. The model extracts skills and phrases findings, and a check rejects any number that isn't in the evidence.
- 🏷️ **every insight says how sure it is.** Each carries a High, Medium or Low tag and the number of postings behind it.
- 🧾 **it shows its working.** Each run lists the questions asked, the assumptions made, the retries, the warnings, and the postings the numbers rest on.

---

## 🔄 How it works

```mermaid
flowchart TD
    S(("▶ START")) --> LM["🧠 load_memory<br/>LangGraph Store"]
    LM --> A["📝 intake<br/>parse the request"]
    A -->|clear| P["🗺️ plan_search<br/>titles, place, dates"]
    A -->|ambiguous| C[["🙋 clarify<br/>interrupt: ask 1-3 questions"]]
    C --> AA["apply_answers"]
    AA -->|still unusable, max 2 rounds| C
    AA --> P
    P -->|review plan on| AP[["✋ approve_plan<br/>interrupt: approve or edit"]]
    P --> F
    AP --> F["📡 fetch_postings<br/>the model calls the search_jobs tool"]
    F -->|too few, retries left| B["↗️ broaden_search<br/>more days, synonyms, wider place"]
    B --> F
    F -->|enough, or 2 retries used| PA["prepare_analysis"]
    PA -->|"Send x N batches"| AB["⚡ analyze_batch<br/>skills per posting, in parallel"]
    AB --> AG["🧮 aggregate<br/>every number computed in code"]
    AG --> W["✍️ write_brief<br/>Pydantic structured output"]
    W --> M["💾 save_memory<br/>LangGraph Store"]
    M --> E(("■ END"))

    classDef pause fill:#FFF4E5,stroke:#E8590C,stroke-width:2px,color:#5C2A00;
    classDef code fill:#E7F5FF,stroke:#1971C2,stroke-width:2px,color:#0B3C66;
    classDef llm fill:#F3F0FF,stroke:#6741D9,stroke-width:2px,color:#2B1B6B;
    class C,AP pause;
    class AG code;
    class A,P,F,AB,W,B llm;
```

🟠 pauses for the human · 🔵 plain Python · 🟣 calls the LLM

| | Step | What happens |
|:-:|---|---|
| 📝 | **1. Intake** | Free text becomes a typed `HiringRequest` (role, location, country, seniority, work mode, currency). A check in code overrides the model if role or location is actually missing. |
| 🙋 | **2. Clarify** | **Decision 1.** If the request is ambiguous, `interrupt()` pauses the graph with 1–3 questions. Vague answers become recorded assumptions. If role or location is still missing, it asks once more, then proceeds with explicit defaults. |
| 🗺️ | **3. Plan and fetch** | The model drafts a search plan, then calls the `search_jobs` tool itself, choosing title variants and page counts. Postings are deduplicated by id and by title, company and place. |
| ↗️ | **4. Enough postings?** | **Decision 2.** Under 20 relevant postings: widen the date range, add synonym titles, then a wider location, and fetch again. At most twice, then continue with what it has and say so in the brief. |
| ⚡ | **5. Analyse** | Postings are split into batches of 40 and analysed in parallel with the `Send` API. Each batch returns per-posting skills and a relevance flag. A failed batch is logged, not fatal. |
| 🧮 | **6. Compute** | Demand, recency, top employers, salary median and middle 50%, and skill shares are computed in code. Each becomes a *fact* with a posting count and a confidence tag. |
| ✍️ | **7. Write the brief** | The model picks and words the insights from the facts. Code copies the counts and confidence from the fact, sets the salary band from the quartiles, and replaces any sentence with a number it can't trace. |

### 🧾 How a number earns its place

```mermaid
sequenceDiagram
    autonumber
    participant J as Adzuna API
    participant A as Agent graph
    participant M as Gemini
    participant C as Python analysis

    A->>M: plan the search (structured output)
    M-->>A: tool calls: search_jobs(title, pages)
    A->>J: fetch postings (retry, backoff, cache)
    J-->>A: postings
    A->>C: dedupe, filter by title, normalise salaries
    A->>M: each batch of 40: skills and relevant?
    M-->>A: skills per posting
    A->>C: counts, median, quartiles, skill shares
    C-->>A: facts, each with a posting count and confidence
    A->>M: write the brief from these facts only
    M-->>A: insights that cite fact ids
    A->>C: copy counts and confidence from the facts
    Note over C: Any number not found in the facts is rejected and replaced
```

---

## 📸 See it in action

<table>
<tr>
<td width="50%" valign="top">

**🙋 Pause 1: the agent asks first**<br/>
<sub>"Engineer, Texas" is ambiguous, so the graph stops here and waits.</sub>
<img src="assets/screenshots/02-clarify-pause.png" alt="Two clarifying questions" width="100%" />

</td>
<td width="50%" valign="top">

**✋ Pause 2: approve or edit the plan**<br/>
<sub>Edit the JSON and the agent uses your version. The sidebar shows what it remembers.</sub>
<img src="assets/screenshots/03-plan-approval.png" alt="Search plan approval" width="100%" />

</td>
</tr>
</table>

### 📄 The brief

Insight tags and posting counts come from the evidence, not the model. The salary band is the middle 50% of postings that disclose pay, and the run notes record everything the agent assumed.

<img src="assets/screenshots/05-brief-top.png" alt="A market brief for Data Analyst, Bangalore" width="100%" />

<details>
<summary><b>See the whole brief, including the run notes and appendices</b></summary>
<br/>
<img src="assets/screenshots/04-brief.png" alt="The full brief page" width="100%" />
</details>

---

## 🧠 Design decisions that matter

| | |
|---|---|
| 🧮 **An LLM can't be trusted to count** | Counting, salary quartiles, deduplication and confidence are plain Python in [`analysis.py`](talent_scout/analysis.py). The model reads text; it never does arithmetic. |
| 🔗 **Every insight must cite a fact** | The model returns `evidence_id` plus a sentence. Code attaches the posting count and confidence from that fact. A sentence with a number outside the facts is swapped for the fact's own text ([`brief.py`](talent_scout/brief.py)). |
| 🏷️ **Confidence has written rules** | 30 or more postings is High, 10 to 29 is Medium, under 10 is Low. Salary drops one level when under 25% of postings disclose pay, and is capped at Medium when p75/p25 is above 2. Thresholds sit in [`config.py`](talent_scout/config.py). |
| 💰 **Salary data is cleaned, not trusted** | Adzuna's predicted salaries are excluded, since they are estimates. Hourly-looking values are annualised, implausible ones are dropped and counted, and everything is one currency per year. |
| 🛠️ **The model drives the tool, within limits** | `search_jobs` is a `@tool` bound to the model. It chooses titles and page counts. Code enforces the country, caps the calls, and falls back to a direct fetch if the model makes no tool call. |
| ⏸️ **The pause is safe to re-run** | LangGraph re-enters the node on resume, so nothing with side effects runs before `interrupt()`. State is saved by a checkpointer and resumed by `thread_id`. |
| 🔁 **Failure is a first-class path** | Rate limits and timeouts retry with backoff. A removed model skips straight to the fallback. Bad credentials stop the retry loop. Malformed output is retried with the error fed back. A failed batch or brief writer produces a warning, not a crash. |
| 🧠 **Memory fills gaps and never overrides** | A LangGraph `Store` remembers country and currency. It can resolve "Hyderabad" to India without asking, always records that as an assumption, and never replaces something you said. No name means nothing is stored. |
| 🔤 **Plain dicts in the state** | The checkpointer is deprecating Pydantic objects in saved state. State holds plain values and Pydantic validates at each node boundary. |

---

## ✅ Requirements and where they live

| Requirement | Status | Where |
|---|:-:|---|
| LangGraph `StateGraph` with a typed state | ✅ | [`graph.py`](talent_scout/graph.py), [`state.py`](talent_scout/state.py) (every field commented) |
| Pause with `interrupt()`, resume with `Command(resume=...)` | ✅ | `clarify` in [`nodes.py`](talent_scout/nodes.py), resume in [`runner.py`](talent_scout/runner.py) |
| Checkpointer so a paused run resumes on the same thread | ✅ | `MemorySaver` in [`graph.py`](talent_scout/graph.py) |
| Conditional edges: clarify or skip, enough postings or retry (max 2) | ✅ | `route_after_intake`, `enough_postings` in [`nodes.py`](talent_scout/nodes.py) |
| Jobs API as a `@tool` bound to the model | ✅ | [`tools.py`](talent_scout/tools.py), `bind_tools` in [`llm.py`](talent_scout/llm.py) |
| Structured output with Pydantic, JSON and Markdown brief | ✅ | [`schemas.py`](talent_scout/schemas.py), [`brief.py`](talent_scout/brief.py), [`render.py`](talent_scout/render.py) |
| Two sample runs (clear and ambiguous) | ✅ | [`samples/`](samples) |
| Web UI that handles the pause | ✅ | [`app.py`](app.py) |
| Deployed app | ✅ | https://utsav-joveo.streamlit.app/ |
| Second pause: approve or edit the plan | ✅ | `approve_plan` in [`nodes.py`](talent_scout/nodes.py) |
| Parallel batch analysis with `Send` | ✅ | `fan_out`, `analyze_batch` in [`nodes.py`](talent_scout/nodes.py) |
| Retries or fallback model for malformed output | ✅ | `structured()` in [`llm.py`](talent_scout/llm.py) |
| Long-term memory with a LangGraph `Store` | ✅ | [`memory.py`](talent_scout/memory.py), `load_memory` and `save_memory` nodes |

**Edge cases the agent handles**

| Edge case | What it does |
|---|---|
| Over 200 postings | Batches of 40, merged by a reducer. Capped at 400 and the cap is reported. |
| Niche role or small place | Broadens twice, then reports honestly. "Quantum Computing Researcher, Boise" returned 0 postings and said so. |
| Vague request or vague answer | Asks again at most twice, then proceeds with assumptions recorded in the run notes. |
| Hourly, annual or missing salary | Annualises hourly pay, drops predicted and implausible values, and reports the share that disclose. |
| API rate limits, timeouts, errors | Retries with backoff and `Retry-After`, keeps partial results, stops retrying on bad credentials. |

---

## 🏗️ Architecture

**State.** One typed `ScoutState`: the parsed `request`, pending `questions` and the `qa` history, the `plan`, `fetched` and relevant `postings`, `batch_results` (with an `operator.add` reducer so parallel branches can all write to it), `stats` and `facts` computed in code, and the finished `brief`. `assumptions` and `warnings` accumulate and become the brief's run notes. `preferences` holds the Store's memory for the user.

**Two kinds of persistence.** The checkpointer holds the state of *one run*, so a pause survives between two calls. The Store holds facts about *a user*, shared by every run.

### Tech stack

| Area | Technology |
|---|---|
| **Agent** | LangGraph `StateGraph`, `interrupt`, `Command`, `Send`, `MemorySaver`, and a SQLite `Store` |
| **LLM** | Google Gemini through LangChain `init_chat_model` (swap to OpenAI or Anthropic with one env var) |
| **Tools** | LangChain `@tool` with `bind_tools` |
| **Output** | Pydantic v2 models with `with_structured_output`, plus a hand-rolled retry and fallback layer |
| **Jobs data** | Adzuna API through `httpx`, with retries, backoff and an on-disk response cache |
| **UI** | Streamlit, deployed on Streamlit Community Cloud |
| **Tests** | pytest: 68 tests, no keys and no network needed |

---

## ⚠️ Honest limitations

- 📏 **Skills are undercounted.** Adzuna returns about 500 characters per posting, so skills mentioned later are never seen. SQL appears in 14% of Bangalore postings, which is a floor.
- 💸 **Pay data is thin.** In the Bangalore sample, 4 of 36 postings disclose pay, so the salary insight is tagged Low. There is no currency conversion.
- 📉 **The hiring outlook uses demand-side data only.** There is no candidate-supply data, so "Hard to fill" is an inference.
- 🎯 **Relevance is unverified.** A title-token filter plus a model check drops off-target postings, and I did not hand-label them to measure accuracy.
- 🔬 **Testing limits.** My largest live run was 100 postings. The over-200 path (7 parallel batches) is tested against a fake API, and real HTTP failures are tested against a local server.
- 💾 **Temporary storage on the free host.** Paused runs and long-term memory reset when the app restarts.
- 🌍 **Supported countries:** at, au, be, br, ca, ch, de, es, fr, gb, in, it, mx, nl, nz, pl, sg, us, za (Adzuna's list).

The one-page write-up with the failure modes in full is in [**WRITEUP.md**](WRITEUP.md).

---

## 👤 About

<div align="center">

### Built by Utsav Singh

<p>
<a href="https://github.com/Utsav-Singh-35" target="_blank"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/></a>
<a href="https://www.linkedin.com/in/utsavsingh35/" target="_blank"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"/></a>
<a href="https://utsavsingh35.vercel.app/" target="_blank"><img src="https://img.shields.io/badge/Portfolio-000000?style=for-the-badge&logo=vercel&logoColor=white" alt="Portfolio"/></a>
</p>

</div>

---

## 🛠️ For developers

<details>
<summary><b>Setup, run, test, deploy and project layout</b></summary>

### Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Utsav-Singh-35/Joveo_Assesment.git
cd Joveo_Assesment
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
```

Fill in `.env` (never commit it):

| Variable | What it is |
|---|---|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Free at https://developer.adzuna.com/ |
| `LLM_MODEL` | `provider:model`. Default `google_genai:gemini-3.5-flash-lite` |
| `GOOGLE_API_KEY` | From Google AI Studio (or `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` for those providers) |
| `FALLBACK_LLM_MODEL` | Optional second model, used if the first fails or keeps returning malformed output |
| `APP_PASSWORD` | Optional access code for the web UI |

Adzuna keys start with a small test quota. Each page of results is one API call, so the agent fetches one page per title by default and **caches responses in `.cache/` for 24 hours**. Repeating a request costs no quota.

### Run

```bash
# Web UI at http://localhost:8501
streamlit run app.py

# Command line: a clear request goes straight through
python -m talent_scout "Data Analyst, Bangalore" --out samples/data_analyst_bangalore

# An ambiguous request pauses and asks in the terminal
python -m talent_scout "Engineer, Texas" --out samples/engineer_texas

# Options
python -m talent_scout "..." --review-plan     # second pause: approve or edit the search plan
python -m talent_scout "..." --user ana        # whose long-term memory to use (default: "default")
python -m talent_scout "..." --no-memory       # read and write no memory
python -m talent_scout "..." --forget          # erase remembered preferences first
```

`--out` writes `brief.json`, `brief.md`, `questions.json` and `evidence.json` (the postings behind the numbers, with links).

### Test

```bash
python -m pytest -q
```

68 tests, no keys and no network. They cover dedupe, relevance, salary and skill normalisation, confidence thresholds, pause and resume on one thread, the two-retry broadening loop, 260-posting parallel batching and the posting cap, failed batches, real HTTP 429, 5xx and timeout handling against a local server, LLM retry and fallback switching, the web UI (both pauses, access code, memory sidebar), and long-term memory (SQLite persistence, user isolation, never overriding the user).

### Deploy (Streamlit Community Cloud)

1. Push the repo to GitHub (public for the free tier).
2. At https://share.streamlit.io choose **Create app**, pick this repo, branch `main`, main file `app.py`.
3. Under **Advanced settings → Secrets** paste:

   ```toml
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   GOOGLE_API_KEY = "..."
   LLM_MODEL = "google_genai:gemini-3.5-flash-lite"
   # APP_PASSWORD = "optional-access-code"
   ```

4. Deploy. Top-level secrets become environment variables, which is what `config.py` reads.

Without `APP_PASSWORD` anyone with the link can spend your LLM and Adzuna quota.

### Project layout

| Path | Contents |
|---|---|
| `talent_scout/state.py` | The graph state, field by field |
| `talent_scout/schemas.py` | Pydantic models: LLM outputs, postings, stats, the brief |
| `talent_scout/nodes.py` | Graph nodes and the routing functions |
| `talent_scout/graph.py` | `StateGraph` wiring |
| `talent_scout/analysis.py` | Dedupe, relevance, salary, skills, stats, facts and confidence, all plain code |
| `talent_scout/brief.py` | Merges model wording with computed facts, and rejects ungrounded numbers |
| `talent_scout/adzuna.py` | Jobs API client: paging, retry and backoff, cache, defensive parsing |
| `talent_scout/tools.py` | The `search_jobs` `@tool` |
| `talent_scout/llm.py` | Model creation, structured-output retries, fallback model |
| `talent_scout/prompts.py` | Every prompt in one file |
| `talent_scout/memory.py` | Long-term memory on a LangGraph `Store` (SQLite) |
| `talent_scout/runner.py` | Start, pause and resume helper shared by the CLI and the UI |
| `app.py` | The Streamlit UI |
| `samples/` | Two sample runs: JSON brief, Markdown brief, questions asked, evidence |
| `assets/screenshots/` | Images used in this README |
| `tests/` | The test suite |

</details>

---

<div align="center">
<sub>Built for the Joveo AI Enablement Intern technical assessment. Job data from the <a href="https://developer.adzuna.com/">Adzuna API</a>.</sub>
</div>

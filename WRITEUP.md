# Talent Market Scout: write-up

## Architecture

A LangGraph `StateGraph` over a typed `ScoutState` (`talent_scout/state.py`, every field commented):
load_memory, intake, clarify (optional), plan, fetch, broaden (optional), parallel analysis,
aggregate, write brief, save_memory.

Routing lives in the graph as conditional edges: `route_after_intake` (clear or ask) and
`enough_postings` (analyse or broaden, max two retries). I split work by what must be reliable.
Counting, salary quartiles, deduplication and confidence tags are code, because an LLM cannot be
trusted to count. The model parses the request, picks search terms through a bound `@tool`, extracts
skills per posting (in parallel batches with `Send`, merged by an `operator.add` reducer) and phrases
findings. Every insight cites a computed fact: the posting count and confidence tag come from the fact,
and any number in model prose that is not in the facts is replaced. `evidence.json` lists the postings
behind each run. Confidence: 30+ postings High, 10-29 Medium, under 10 Low; salary drops a level when
under 25% of postings disclose pay, and is capped at Medium when p75/p25 exceeds 2.

## Human-in-the-loop and memory

`clarify` calls `interrupt()` with 1-3 questions. The caller resumes with `Command(resume=answers)` on
the same `thread_id`; the `MemorySaver` checkpoint restores state, LangGraph re-enters the node, and
`interrupt()` returns the answers. Nothing before the interrupt has side effects, so re-entry is safe.
Vague answers become recorded assumptions; if role or location is still missing the agent asks once
more, then proceeds with explicit defaults. `--review-plan` adds a second pause to approve or edit the
search plan. A LangGraph `Store` (SQLite) remembers a user's market and currency across runs, so
"Hyderabad" no longer triggers an India-or-Pakistan question. Memory never overrides what the user
stated, and no user name means nothing is stored.

## Failure modes

- **Skills are undercounted.** Adzuna gives about 500 characters per posting. SQL appears in 14% of
  Bangalore postings and 3% of Austin postings, which is a floor.
- **Pay data is thin.** 4 of 36 Bangalore postings disclose pay (tagged Low); Austin had 25 of 74.
  Adzuna's predicted salaries are excluded. No currency conversion.
- **Outlook is demand-side only.** There is no candidate-supply data, so "Hard to fill" is inference.
- **Relevance is unverified.** The model dropped 14 of 50 Bangalore postings as off-target and I did
  not hand-check them. Niche roles return nothing: "Quantum Computing Researcher, Boise" found 0
  postings after two broadening steps, and its "Competitive" outlook is a neutral placeholder.
- **Name matching is rule-based.** Skill aliases are a hand-written list plus fuzzy matching;
  employer names strip common suffixes. Both miss unusual variants.
- **Limits of testing.** The largest live run was 100 postings; the over-200 path (7 parallel batches)
  is tested only against a fake API. I never saw a real 429 from Adzuna; retry logic is tested against
  a local server that returns 429s, 5xxs and timeouts.

## What's next

Fetch full posting text (Adzuna's snippets cap skill accuracy); add a supply-side signal so the
outlook is not demand-only; use a Postgres checkpointer so paused runs survive restarts; build a
hand-labelled set of postings to measure relevance and skill-extraction accuracy.

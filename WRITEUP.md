# Talent Market Scout: write-up

## Architecture

A LangGraph `StateGraph` with a typed state (`talent_scout/state.py`). The flow is
intake, clarify (optional), plan, fetch, broaden (optional), analyse in parallel, aggregate, write.

**State.** `request` holds the parsed role and location. `questions` and `qa` hold the pending
questions and every exchange. `plan` is the search plan. `fetched` is the deduplicated postings and
`postings` the relevant subset. `batch_results` has a reducer (`operator.add`) because parallel
`Send` branches write to it at once. `stats` and `facts` are computed in code. `assumptions` and
`warnings` are reducer-backed lists that feed the brief's run notes. Values are plain dicts so the
checkpointer can serialise them.

**Why this shape.** Routing decisions live in the graph as conditional edges, so they can be read
and tested: `route_after_intake` (clear or ask) and `enough_postings` (analyse or broaden, max two
retries). I split work by what must be reliable. Counting, salary statistics, deduplication and
confidence tags are code, because an LLM cannot be trusted to count. The model does language work:
parsing the request, choosing search terms, extracting skills from text, phrasing findings.

**Traceability.** Every insight cites a computed fact; the posting count and confidence come from
that fact. Numbers in model prose that are not in the facts are detected and replaced. `evidence.json`
lists the postings behind each run.

## Human-in-the-loop

`clarify` calls `interrupt({"questions": [...]})`. The graph stops and the caller receives the
questions. The caller resumes with `Command(resume=answers)` on the same `thread_id`; the
`MemorySaver` checkpoint restores state, LangGraph re-enters the node, and `interrupt()` returns the
answers. Nothing with side effects runs before the interrupt, so the re-entry is safe. `apply_answers`
folds the answers into the request. Vague answers (for example "anything") become recorded
assumptions. If role or location is still missing, the agent asks once more (two rounds at most),
then proceeds with explicit defaults. An optional second pause (`--review-plan`) lets the user approve
or edit the search plan before any API call.

## Failure modes

- **Skills are undercounted.** Adzuna returns description snippets of about 500 characters, so skills
  mentioned later in a posting are never seen. In the sample runs the top skill (SQL) appears in only
  14% of Bangalore postings and 3% of Austin postings, which is a floor, not the real rate.
- **Salary data is thin.** Only 4 of 36 Bangalore postings disclosed pay, so that salary band is
  tagged Low and rests on four numbers. Austin had 25 of 74 (Medium).
- **Relevance filtering is aggressive and not verified.** The model dropped 14 of 50 Bangalore
  postings as off-target. I did not hand-check whether those drops were right.
- **Niche roles return nothing.** "Quantum Computing Researcher, Boise" found 0 postings even after two
  broadening steps (to 120 days, then Idaho). The brief says so, but the "Competitive" outlook it
  carries is a neutral placeholder, not a finding.
- **Employer names needed merging** ("Oracle" vs "Oracle Corporation" were separate counts at first). The
  suffix-stripping rule is simple and will miss other variants.
- **The hiring outlook is a judgement from demand-side signals only.** There is no candidate-supply
  data, so "Hard to fill" is an inference, not a measurement.
- **Relevance can be wrong.** A title-token filter plus an LLM check misses unusual titles and can
  admit near-misses ("Data Analyst Trainer" is caught; some adjacent roles may not be).
- **Salary bias.** Only postings that disclose pay contribute; those skew toward certain employers.
  Predicted salaries are excluded, which can leave very few data points. No currency conversion.
- **Wider search, noisier data.** Broadening to a state or longer date range brings in postings from
  outside the original request. This is recorded in the run notes but still dilutes the result.
- **Skill name normalisation is a hand-written alias list** plus the model's own naming, so rare
  variants may be counted separately.
- **Parallel batches can hit LLM rate limits.** Concurrency is capped and failed batches are skipped
  with a warning, which reduces the number of postings analysed.

## What's next

- Fetch full posting pages (where terms allow) or use a source with full descriptions.
- Add a supply-side signal (for example labour-force data) so the outlook is not demand-only.
- Persist checkpoints (SQLite/Postgres saver) and add a LangGraph `Store` for remembered preferences
  such as currency.
- Embedding-based skill clustering instead of an alias list; evaluation set of hand-labelled
  postings to measure relevance and extraction accuracy.
- Deploy the Streamlit app.

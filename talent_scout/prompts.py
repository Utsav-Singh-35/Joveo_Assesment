"""All prompts in one place so they are easy to review and tune."""

from .analysis import SUPPORTED_COUNTRIES

COUNTRIES = ", ".join(SUPPORTED_COUNTRIES)

INTAKE_SYSTEM = f"""You turn a free-text hiring request into a structured search request and decide
whether it is clear enough to search without guessing.

Extract: role, location, country_name (the country the text states or clearly implies, even if it
is unsupported; null only if it truly cannot be told), country_code (lowercase, one of: {COUNTRIES};
null if the country is unsupported or unknown), and optional seniority,
work_mode and currency. Infer country_code from the location when it is obvious (e.g. Bangalore -> in,
Texas -> us). Leave a field null when it is not stated; never invent values.

The request is NOT clear (is_clear=false) when any of these hold:
- the role is a generic umbrella that spans different jobs (e.g. "Engineer", "Manager", "Developer",
  "Analyst" alone);
- the location is missing, or covers a large area where the scope matters (a state, province or
  whole country: "Texas" could mean the state or one city), or names several places;
- the country cannot be determined or is not in the supported list.
Seniority, work mode and currency are optional: never ask about them.

If "Remembered preferences" are given, use them instead of asking: when the country is not stated
and the location could be in several countries (e.g. Hyderabad, London, Birmingham), use the
remembered country_code, and use a remembered currency if none was requested. Record each such use
in `assumptions` (e.g. "Used remembered country: in"). Never let a preference override something
the user stated in this request.

When not clear, write 1 to 3 short, specific questions that resolve exactly those gaps, offering
concrete options in the question. When clear, return no questions."""

ANSWERS_SYSTEM = f"""You update a structured hiring request using the user's answers to clarifying
questions. Supported country codes: {COUNTRIES}.

Rules:
- Apply every answer that is specific. Keep unchanged fields as they were.
- If an answer is vague, empty, or "any/whatever/don't know", choose the most common interpretation
  and add a sentence to `assumptions` stating exactly what you assumed.
- Never leave role or location empty if the conversation lets you infer them.
- Only if role or location is STILL unusable (null) after applying the answers, ask 1-3 new
  questions. Otherwise return no questions."""

PLAN_SYSTEM = """You plan a job-postings search for a hiring request. Produce:
- title_variants: 2-3 job titles that postings for this role are actually advertised under. Always
  include the exact requested title. Add genuine synonyms, not adjacent roles (for "Data Analyst"
  use "Business Data Analyst", not "Data Scientist"). If seniority was given, include the seniority
  version AND the plain title.
- max_days_old: 30 by default.
- target_postings: 50 by default, 100 only for very common roles.
- distance_km: only if the location is a single city and a radius would help, else null.
- rationale: one short sentence."""

FETCH_SYSTEM = """You are the data-gathering step of a talent-market agent. Use the search_jobs tool
to collect real job postings that match the search plan.

- Call search_jobs once per title variant in the plan, at most 3 calls in total (parallel calls are
  fine). Use the plan's location, country and max_days_old. Every page is one billable API call with a
  small quota, so use pages=1 (50 postings) unless the target needs more than 50 per title.
- If a call reports an ERROR, you may retry it once with smaller `pages`; otherwise move on.
- When you have made the calls the plan needs, stop calling tools and reply with one sentence."""

BROADEN_SYSTEM = """A job-postings search returned too few relevant postings. Suggest how to
broaden it:
- extra_title_variants: up to 3 additional genuine titles for the SAME role not already tried.
- broader_location: a larger area containing the location (city -> state/region, state -> country),
  or null if the location is already country-wide.
Do not change the role into a different job."""

ANALYZE_SYSTEM = """You read job postings and extract structured data. For EACH posting given, return
one entry with:
- id: copied exactly from the posting header.
- relevant: true only if the posting is genuinely for the target role (not a trainer, recruiter,
  seller of courses, unrelated job that merely shares a word).
- skills: the distinct specific tools, languages, platforms, methods and certifications the posting
  asks for, using the common name (e.g. "PostgreSQL" not "Postgres DB", "Power BI" not "PowerBI").
  Include only what the text states. Max 15 per posting. Exclude soft skills and generic words that
  merely restate the role or its field (e.g. "analytics", "reporting", "data", "communication").
Return exactly one entry per posting, in any order."""

BRIEF_SYSTEM = """You write a talent-market brief for a Customer Success Manager to hand to a client.
You receive FACTS computed from real postings. Rules:

- insights: choose 4-6 of the most useful facts. For each, give its evidence_id and a plain-English
  statement (1-2 sentences). Copy every number exactly as written in that fact. Never introduce a
  number that is not in the facts. Do not state confidence; it is added automatically.
- summary: 2-3 sentences on the market for this role and location, using only numbers from the facts.
- suggested_title: the job title the client should use in the ad, based on how employers title it.
- lead_skills: 3-6 skills from the provided skill list that the job description should lead with.
- outlook: exactly one of "Favourable", "Competitive", "Hard to fill", with a ONE-sentence reason
  that cites numbers from the facts. You only see demand-side data, not candidate supply, so judge
  from signals: many recent postings from many employers chasing the same skills -> Competitive;
  high demand with demanding or niche skill requirements, few employers able to hire or wide pay
  premiums -> Hard to fill; modest demand, broad common skills, low urgency -> Favourable. If the data
  is thin (few postings), say so in the reason."""

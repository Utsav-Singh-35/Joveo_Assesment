"""Minimal web UI. Run with: streamlit run app.py

It shows the graph's two pauses (clarifying questions, optional plan approval) and resumes the
same LangGraph thread when the user answers.
"""

import hmac
import json
import os

import streamlit as st

from talent_scout import memory
from talent_scout.graph import build_graph
from talent_scout.runner import Run, check_credentials

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="centered")


@st.cache_resource
def get_graph():
    """One graph (and one in-memory checkpointer) shared by all browser sessions."""
    return build_graph()


def step(fn, *args):
    try:
        with st.spinner("The agent is working (fetching postings and analysing them)..."):
            fn(*args)
    except Exception as e:  # show the problem instead of a stack trace
        st.session_state.error = f"{type(e).__name__}: {e}"
    st.rerun()


st.title("Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed market brief using real job postings.")

# Optional access code. A public deployment spends your LLM and Adzuna quota, so set APP_PASSWORD
# in the host's secrets to keep strangers from running it. Unset = open (fine for local use).
_password = os.getenv("APP_PASSWORD")
if _password and not st.session_state.get("authed"):
    code = st.text_input("Access code", type="password")
    if code and hmac.compare_digest(code.encode(), _password.encode()):
        st.session_state.authed = True
        st.rerun()
    if code:
        st.error("Wrong access code.")
    st.stop()

problems = check_credentials()
if problems:
    st.error("Setup needed:\n\n" + "\n".join(f"- {p}" for p in problems))
    st.stop()

if err := st.session_state.pop("error", None):
    st.error(err)

# ---- long-term memory (LangGraph Store): optional, keyed by a name the user types ----------
with st.sidebar:
    st.subheader("Memory")
    st.caption("Enter a name and the agent remembers your market and currency between runs.")
    user_id = memory.clean_user_id(st.text_input("Your name (optional)", key="user_name"))
    if user_id:
        saved = memory.load(get_graph().store, user_id)
        if saved:
            st.json({k: v for k, v in saved.items() if v})
            if st.button("Forget me"):
                memory.forget(get_graph().store, user_id)
                st.rerun()
        else:
            st.write("Nothing remembered yet.")

run: Run | None = st.session_state.get("run")

if run is None or run.done:
    with st.form("request"):
        text = st.text_input("Hiring request", placeholder="Data Analyst, Bangalore")
        review = st.checkbox("Let me review the search plan before postings are fetched")
        submitted = st.form_submit_button("Build brief")
    if submitted and text.strip():
        st.session_state.run = Run(graph=get_graph(), user_id=user_id)
        step(st.session_state.run.start, text.strip(), review)

if run and run.pending:
    pending = run.pending
    if pending["type"] == "clarify":
        st.subheader("A few questions first")
        with st.form("clarify"):
            answers = [st.text_input(q, key=f"q{i}-{hash(q)}") for i, q in enumerate(pending["questions"])]
            if st.form_submit_button("Continue"):
                step(run.resume, answers)
    elif pending["type"] == "approve_plan":
        st.subheader("Review the search plan")
        with st.form("plan"):
            edited = st.text_area("Plan (edit the JSON if you want to change it)",
                                  json.dumps(pending["plan"], indent=2), height=300)
            if st.form_submit_button("Approve and fetch"):
                try:
                    new = json.loads(edited)
                except json.JSONDecodeError:
                    st.error("That is not valid JSON.")
                    st.stop()
                step(run.resume, new if new != pending["plan"] else True)

if run and run.done:
    brief = run.result["brief"]
    st.markdown(run.result["brief_markdown"])
    c1, c2 = st.columns(2)
    c1.download_button("Download JSON", json.dumps(brief, indent=2), "brief.json", "application/json")
    c2.download_button("Download Markdown", run.result["brief_markdown"], "brief.md", "text/markdown")
    with st.expander("Postings behind these numbers"):
        st.dataframe(
            [{k: p.get(k) for k in ("title", "company", "location", "created", "salary_min", "salary_max", "url")}
             for p in run.result.get("postings", [])]
        )

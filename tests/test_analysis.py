from datetime import datetime, timedelta, timezone

from talent_scout import analysis
from talent_scout.schemas import Posting


def P(i, title="Data Analyst", company="Acme", location="Bangalore", lo=None, hi=None,
      predicted=False, days=3, currency="INR"):
    return Posting(
        id=str(i), title=title, company=company, location=location,
        created=datetime.now(timezone.utc) - timedelta(days=days),
        salary_min=lo, salary_max=hi, salary_is_predicted=predicted, currency=currency,
    )  # fmt: skip


def test_dedupe_by_id_and_by_content():
    a = P(1)
    repost = P(2)  # same title/company/location, new id
    other = P(3, company="Globex")
    out = analysis.dedupe([a, repost, other, P(1, company="X")])
    assert [p.id for p in out] == ["1", "3"]


def test_dedupe_against_existing():
    out = analysis.dedupe([P(1), P(2, company="B")], existing=[P(1)])
    assert [p.id for p in out] == ["2"]


def test_relevance_filter():
    postings = [P(1, "Senior Data Analyst"), P(2, "Analyst"), P(3, "Data Scientist"), P(4, "Data Analyst - Trainee")]
    kept = analysis.filter_relevant(postings, ["Data Analyst"])
    assert {p.id for p in kept} == {"1", "4"}


def test_salary_hourly_and_annual_and_predicted():
    assert analysis.annual_salary(P(1, lo=1_200_000, hi=1_800_000))[0] == 1_500_000
    # hourly INR rate gets annualised
    v, status = analysis.annual_salary(P(2, lo=700, hi=900))
    assert status == "ok" and v == 800 * 2080
    assert analysis.annual_salary(P(3, lo=1_000_000, hi=1_000_000, predicted=True)) == (None, "predicted")
    assert analysis.annual_salary(P(4)) == (None, "none")
    assert analysis.annual_salary(P(5, lo=9_999_999_999, hi=9_999_999_999))[1] == "implausible"


def test_salary_stats_quartiles_and_share():
    postings = [P(i, company=f"c{i}", lo=v, hi=v) for i, v in enumerate([800_000, 1_000_000, 1_200_000, 1_400_000, 1_600_000])]
    postings += [P(10 + i, company=f"n{i}") for i in range(5)]  # no pay
    s = analysis.salary_stats(postings, "INR")
    assert s.n_disclosed == 5 and s.share_disclosed == 0.5
    assert (s.p25, s.median, s.p75) == (1_000_000, 1_200_000, 1_400_000)


def test_salary_stats_none_when_no_pay():
    assert analysis.salary_stats([P(1)], "INR") is None


def test_skill_variants_merge_and_count_once_per_posting():
    assert analysis.canonical_skill("Postgres") == analysis.canonical_skill("PostgreSQL") == "PostgreSQL"
    assert analysis.canonical_skill("power bi") == analysis.canonical_skill("PowerBI")
    s = analysis.posting_skill_set(["SQL", "sql", "Postgres", "PostgreSQL", " Excel "])
    assert s == {"SQL", "PostgreSQL", "Excel"}


def test_compute_stats_counts_skill_once_per_posting():
    postings = [P(1, company="A"), P(2, company="A"), P(3, company="B")]
    skills = {"1": {"SQL"}, "2": {"SQL", "Excel"}, "3": set()}
    st = analysis.compute_stats(
        n_fetched=5, n_after_dedupe=4, postings=postings, skills_by_id=skills,
        window_days=30, currency="INR",
    )  # fmt: skip
    assert st.n_relevant == 3 and st.n_analysed == 3
    assert st.skills[0].skill == "SQL" and st.skills[0].postings == 2
    assert st.top_employers[0].name == "A" and st.top_employers[0].postings == 2
    assert st.recency.pct_last_14_days == 100.0


def test_confidence_thresholds():
    assert analysis.confidence_for(30) == "High"
    assert analysis.confidence_for(29) == "Medium"
    assert analysis.confidence_for(10) == "Medium"
    assert analysis.confidence_for(9) == "Low"
    assert analysis.confidence_for(40, disclosure_share=0.1) == "Medium"  # sparse disclosure
    assert analysis.confidence_for(40, spread=3.0) == "Medium"  # wide spread


def test_numbers_grounded():
    facts = "Median 1,200,000; 45 postings; 80% recent"
    assert analysis.numbers_grounded("About 45 postings, median 1,200,000.", facts)
    assert not analysis.numbers_grounded("About 450 postings.", facts)
    assert analysis.numbers_grounded("The top 3 employers.", facts)  # small integers are allowed


def test_batches():
    assert analysis.batches(list(range(5)), 2) == [[0, 1], [2, 3], [4]]


def test_employer_name_variants_are_merged():
    postings = [P(1, company="Oracle"), P(2, company="Oracle Corporation"), P(3, company="Oracle, Inc."), P(4, company="Dell, Inc.")]
    st = analysis.compute_stats(
        n_fetched=4, n_after_dedupe=4, postings=postings, skills_by_id={},
        window_days=30, currency="USD",
    )  # fmt: skip
    assert st.top_employers[0].name == "Oracle" and st.top_employers[0].postings == 3
    assert st.n_with_employer == 4


def test_salary_hourly_usd_and_one_sided_and_zero_values():
    hourly = analysis.annual_salary(P(1, lo=40, hi=50, currency="USD"))
    assert hourly == (45 * 2080, "ok")
    assert analysis.annual_salary(P(2, lo=90_000, currency="USD")) == (90_000, "ok")  # only a minimum
    assert analysis.annual_salary(P(3, hi=120_000, currency="USD")) == (120_000, "ok")  # only a maximum
    assert analysis.annual_salary(P(4, lo=0, hi=0, currency="USD"))[1] == "none"
    assert analysis.annual_salary(P(5, lo=-5, hi=None, currency="USD"))[1] == "none"


def test_salary_mixed_hourly_and_annual_end_up_in_one_period():
    postings = [P(1, company="a", lo=50, hi=50, currency="USD"), P(2, company="b", lo=104_000, hi=104_000, currency="USD")]
    s = analysis.salary_stats(postings, "USD")
    assert s.n_disclosed == 2 and s.median == 104_000 and s.period == "year"  # 50/h * 2080 == 104,000


def test_salary_stats_when_all_pay_is_predicted():
    assert analysis.salary_stats([P(1, lo=1_000_000, hi=1_000_000, predicted=True)], "INR") is None


def test_skill_cleaning_and_fuzzy_merge_of_rare_variants():
    assert analysis.canonical_skill("SQL (MySQL)") == "SQL"
    assert analysis.canonical_skill("Python programming") == "Python"
    assert analysis.canonical_skill("Amazon Redshift") == analysis.canonical_skill("AWS Redshift") == "Redshift"
    assert analysis.canonical_skill("Scikit Learn") == analysis.canonical_skill("sklearn") == "scikit-learn"
    merged = analysis.merge_similar_skills({"1": {"Kubernetes"}, "2": {"Kubernetes"}, "3": {"Kubernets"}})
    assert merged["3"] == {"Kubernetes"}


def test_fuzzy_merge_does_not_merge_different_versions_or_short_names():
    merged = analysis.merge_similar_skills(
        {"1": {"Python 3", "Java"}, "2": {"Python 3"}, "3": {"Python 2", "Javas"}}
    )
    assert merged["3"] == {"Python 2", "Javas"}  # different versions / too short to judge

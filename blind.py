"""Phrasings written after the catalog, never used to build it: the user's own transcript plus new wordings."""
import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "/home/claude/datanl")
from datanl.agent import Agent
from usecases import load
SETS = {
"cholesterol_mortality": [
  ("EDA", "profile"), ("wtf", "abstain"), ("bar chart", "ask"), ("total-to-HDL ratio", "distribution"),
  ("distirbution cycle", "counts"), ("distiburtion cycle", "counts"), ("mean of columns", "stats"), ("summarize data", "profile"),
  ("whats in this data", "profile"), ("explore this", "profile"), ("give me a quick profile of the table", "profile"),
  ("nulls?", "missing"), ("how complete is ldl", "missing"), ("any dupes", "duplicates"), ("first 20 rows", "head"),
  ("plot age", "distribution"), ("hist of hdl", "distribution"), ("bar plot of race", "counts"), ("how is triglycerides spread", "distribution"),
  ("hdl percentiles", "quantiles"), ("is triglycerides skewed", "normality"), ("extreme values in triglycerides", "outliers"),
  ("what is hdl correlated with", "correlates"), ("corr heatmap", "corr"), ("hdl against ldl", "relationship"),
  ("boxplot hdl by sex", "box"), ("sex split by race", "crosstab"), ("how many of each race", "counts"),
  ("oldest 10 people", "rows"), ("rows where hdl is over 100", "rows"), ("group the people into clusters", "cluster"),
  ("avg ldl per race", "breakdown"), ("std of total cholesterol", "summary"), ("death rate for men vs women", "compare"),
],
"ai_salary_majors": [
  ("EDA", "profile"), ("salary", "ask"), ("starting salary", "distribution"), ("starting salary by broad field", "breakdown"),
  ("which broad field pays the most", "top"), ("ai exposure vs starting salary", "relationship"), ("what correlates with ai exposure", "correlates"),
  ("top 10 majors by starting salary", "rows|top"), ("histogram of ai exposure", "distribution"), ("missing values", "missing"),
  ("how many graduates in total", "summary"), ("outliers in starting salary", "outliers"), ("cluster the majors", "cluster"),
],
}
for name, cases in SETS.items():
    S = load(name); ok = 0
    for q, exp in cases:
        r = Agent(S, outdir="/tmp/bl").respond(q)
        got = (r.get("spec") or {}).get("recipe") if r["outcome"] in ("act", "approve") else r["outcome"]
        good = got in exp.split("|") or (exp == "ask" and r["outcome"] == "ask")
        ok += good
        if not good:
            print("   MISS %-42s want %-14s got %-12s %s" % (q, exp, got, r["say"][:80]))
    print("%s: %d / %d" % (name.split("/")[-1], ok, len(cases)))

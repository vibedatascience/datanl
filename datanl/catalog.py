"""The 100 questions any table should answer, gathered from what classic Kaggle EDA notebooks and ydata-profiling do:
Marcelino's "Comprehensive data exploration" (the target alone, the target against every column, missing data,
outliers, normality), the Titanic notebooks (head, info, describe, a count plot of the target, its rate by group),
and profiling reports (overview, alerts, variables, correlations, missing values, duplicates, sample).

Each is a template filled from the dataset's own columns: {num} and {num2} number columns, {cat} and {cat2} label
columns, {rate} a 0/1 column, {val} and {val2} two values of {cat}, {cut} a number inside {num}'s range.
The expected recipe may list alternatives with "|". Used as the help list and as the test set."""

USES = [
    # overview and data quality
    ("overview", "eda", "profile"),
    ("overview", "do an EDA", "profile"),
    ("overview", "summarize the data", "profile"),
    ("overview", "give me an overview", "profile"),
    ("overview", "profile this dataset", "profile"),
    ("overview", "what's in this data", "profile"),
    ("overview", "tell me about this dataset", "profile"),
    ("overview", "any data quality issues", "profile"),
    ("overview", "show me the first rows", "head"),
    ("overview", "head", "head"),
    ("overview", "show the last 10 rows", "tail"),
    ("overview", "random sample of rows", "sample"),
    ("overview", "how many rows and columns", "shape"),
    ("overview", "shape of the data", "shape"),
    ("overview", "what columns are there", "columns"),
    ("overview", "data types", "columns"),
    ("overview", "info", "columns"),
    ("overview", "missing values", "missing"),
    ("overview", "which columns have nulls", "missing"),
    ("overview", "how many missing values in {num}", "missing"),
    ("overview", "duplicates", "duplicates"),
    ("overview", "are there duplicate rows", "duplicates"),
    ("overview", "summary statistics", "stats"),
    ("overview", "describe", "stats"),
    ("overview", "unique values per column", "uniques"),
    ("overview", "high cardinality columns", "uniques"),
    ("overview", "constant columns", "constant"),
    ("overview", "memory usage", "memory"),
    ("overview", "which columns have zeros", "stats"),
    ("overview", "outliers", "outliers"),
    # one number column (the target alone)
    ("number", "{num}", "distribution"),
    ("number", "distribution of {num}", "distribution"),
    ("number", "histogram of {num}", "distribution"),
    ("number", "describe {num}", "distribution"),
    ("number", "summary of {num}", "distribution"),
    ("number", "average {num}", "summary"),
    ("number", "median {num}", "summary"),
    ("number", "max {num}", "summary"),
    ("number", "min {num}", "summary"),
    ("number", "standard deviation of {num}", "summary"),
    ("number", "variance of {num}", "summary"),
    ("number", "range of {num}", "quantiles"),
    ("number", "percentiles of {num}", "quantiles"),
    ("number", "quartiles of {num}", "quantiles"),
    ("number", "skewness of {num}", "normality"),
    ("number", "is {num} normally distributed", "normality"),
    ("number", "outliers in {num}", "outliers"),
    ("number", "box plot of {num}", "box"),
    ("number", "how many unique values in {num}", "uniques"),
    ("number", "total {num}", "summary"),
    # one label column (the count plot)
    ("label", "{cat}", "counts"),
    ("label", "count by {cat}", "counts|breakdown"),
    ("label", "value counts of {cat}", "counts"),
    ("label", "frequency of {cat}", "counts"),
    ("label", "bar chart of {cat}", "counts"),
    ("label", "pie chart of {cat}", "counts"),
    ("label", "distribution of {cat}", "counts"),
    ("label", "most common {cat}", "counts|top"),
    ("label", "how many unique {cat}", "uniques"),
    ("label", "share of each {cat}", "counts"),
    # two numbers
    ("two numbers", "correlation between {num} and {num2}", "relationship"),
    ("two numbers", "scatter plot of {num} vs {num2}", "relationship"),
    ("two numbers", "{num} vs {num2}", "relationship"),
    ("two numbers", "is {num} related to {num2}", "relationship"),
    ("two numbers", "correlation matrix", "corr"),
    ("two numbers", "correlations", "corr"),
    ("two numbers", "heatmap", "corr"),
    ("two numbers", "what correlates with {num}", "correlates"),
    ("two numbers", "which columns are most related to {num}", "correlates"),
    ("two numbers", "strongest correlations", "corr"),
    # a number by a label
    ("number by label", "average {num} by {cat}", "breakdown"),
    ("number by label", "{num} by {cat}", "breakdown"),
    ("number by label", "compare {num} across {cat}", "compare"),
    ("number by label", "box plot of {num} by {cat}", "box"),
    ("number by label", "distribution of {num} by {cat}", "compare"),
    ("number by label", "which {cat} has the highest {num}", "top"),
    ("number by label", "top 5 {cat} by {num}", "top"),
    ("number by label", "is {num} different between {val} and {val2}", "compare"),
    ("number by label", "median {num} by {cat}", "breakdown"),
    ("number by label", "bar chart of {num} by {cat}", "breakdown"),
    # two labels
    ("two labels", "{cat} by {cat2}", "crosstab"),
    ("two labels", "crosstab of {cat} and {cat2}", "crosstab"),
    ("two labels", "{cat} vs {cat2}", "crosstab"),
    ("two labels", "is {cat} related to {cat2}", "crosstab"),
    # a 0/1 target
    ("target", "{rate} rate by {cat}", "breakdown"),
    ("target", "{rate} by {num}", "breakdown"),
    ("target", "what predicts {rate}", "model"),
    ("target", "class balance of {rate}", "counts|summary"),
    ("target", "what drives {num}", "model"),
    # more than two, and time
    ("more", "average {num} by {cat} and {cat2}", "heatmap"),
    ("more", "{num} over time", "trend"),
    ("more", "trend of {num}", "trend"),
    ("more", "count over time", "trend"),
    ("more", "line chart of {num}", "trend"),
    # rows
    ("rows", "top 10 rows by {num}", "rows"),
    ("rows", "rows with the highest {num}", "rows"),
    ("rows", "sort by {num}", "rows"),
    ("rows", "show rows where {num} is over {cut}", "rows"),
    # groups
    ("groups", "cluster the data", "cluster"),
    ("groups", "find segments", "cluster"),
    # places (any table with latitude and longitude)
    ("places", "map", "map"),
    ("places", "show the rows on a map", "map"),
]

# not analysis, or not enough to act on: these must ask or refuse, never act
GUARDS = [("wtf", "abstain"), ("bar chart", "ask"), ("plot", "ask"), ("write me a poem", "abstain"), ("asdfgh", "abstain")]


def slots(S):
    """the columns and values a template is filled with, chosen from the data alone"""
    import numpy as np
    meas = [c for c in S.cols("measure") if S.df[c].isna().mean() <= 0.2 and S.df[c].nunique() > 10 and c != S.timeline]
    cats = [c for c in S.cols("category") if 2 <= S.df[c].nunique() <= 30 and S.df[c].isna().mean() <= 0.2]
    rates = S.cols("rate")
    out = {}
    if meas:
        out["num"] = S.label(meas[0])
        out["cut"] = "%g" % float("%.2g" % np.nanpercentile(S.df[meas[0]], 90))
    if len(meas) > 1:
        out["num2"] = S.label(meas[1])
    if cats:
        out["cat"] = S.label(cats[0])
        vc = S.df[cats[0]].value_counts()
        out["val"], out["val2"] = str(vc.index[0]).lower(), str(vc.index[1]).lower()
    if len(cats) > 1:
        out["cat2"] = S.label(cats[1])
    if rates:
        out["rate"] = S.label(rates[0]).split(" (")[0]
    out["_time"] = bool(S.cols("time") or S.timeline)
    out["_coord"] = len(S.cols("coord")) >= 2
    return out


def questions(S):
    """→ [(group, question, expected)] for this dataset; a template whose columns the data lacks is skipped"""
    import string
    sl = slots(S)
    out = []
    for group, tpl, exp in USES:
        need = [f for _, f, _, _ in string.Formatter().parse(tpl) if f]
        if any(n not in sl for n in need):
            continue
        if "over time" in tpl or "trend" in tpl or "line chart" in tpl:
            if not sl["_time"]:
                continue
        if group == "places" and not sl["_coord"]:
            continue
        out.append((group, tpl.format(**sl), exp))
    return out

"""40 phrasings never used while building, each with the reading it should get. Scored like TermNL:
right (acted, right reading), asked (a question instead of acting), wrong-acted (the dangerous one), refused."""
import sys
sys.path.insert(0, "/home/claude/datanl")
from datanl.schema import Schema
from datanl.agent import Agent

S = Schema("/home/claude/datanl/data/flights.csv", "/home/claude/datanl/data/flights.words.md")
# (question, recipe, metric, group-or-x) ; None = don't care ; "abstain" = should refuse
CASES = [] if len(sys.argv) > 1 else [
    ("which airline has the longest departure delays", "top", "dep_delay", "airline"),
    ("mean arrival delay per airport", "breakdown", "arr_delay", "origin"),
    ("how late are flights on average", "summary", "late", None),
    ("what percent of flights arrive late", "summary", "late", None),
    ("arrival delay by destination", "breakdown", "arr_delay", "dest"),
    ("show me departure delays across the week", "breakdown", "dep_delay", "weekday"),
    ("monthly number of flights", "trend", None, None),
    ("how did air time change through the year", "trend", "air_time", None),
    ("plot the trend in late arrivals", "trend", "late", None),
    ("arrival delay over time for each airport", "trend", "arr_delay", None),
    ("are delta flights later than american", "compare", "late", "airline"),
    ("compare departure delay for jetblue vs united", "compare", "dep_delay", "airline"),
    ("do newark flights leave later than jfk ones", "compare", None, "origin"),
    ("is there a difference in air time between the three airports", "compare", "air_time", "origin"),
    ("histogram of arrival delay", "distribution", "arr_delay", None),
    ("how spread out is the distance", "distribution", "distance", None),
    ("is wind related to departure delay", "relationship", "dep_delay", "wind_speed"),
    ("correlation between temperature and arrival delay", "relationship", "arr_delay", "temp"),
    ("does visibility affect arrival delay", "relationship", "arr_delay", "visib"),
    ("what explains departure delay", "model", "dep_delay", None),
    ("build a model to predict late arrivals", "model", "late", None),
    ("which factors make flights late", "model", "late", None),
    ("busiest destinations", "top", None, "dest"),
    ("5 airlines with the fewest flights", "top", None, "airline"),
    ("top 3 airports by average departure delay", "top", "dep_delay", "origin"),
    ("how many flights went to boston", "summary", None, None),
    ("total distance flown by united", "summary", "distance", None),
    ("median arrival delay for delta in december", "summary", "arr_delay", None),
    ("late share by hour of day", "breakdown", "late", "hour"),
    ("flights per weekday", "breakdown", None, "weekday"),
    ("average distance by airline at laguardia", "breakdown", "distance", "airline"),
    ("departure delay by airline and month", "heatmap", "dep_delay", "airline"),
    ("number of flights by airport and weekday", "heatmap", None, "origin"),
    ("averge arival dealy by airline", "breakdown", "arr_delay", "airline"),
    ("how windy was it on average", "summary", "wind_speed", None),
    ("who is the ceo of united", "abstain", None, None),
    ("book me a flight to boston", "abstain", None, None),
    ("what is the capital of france", "abstain", None, None),
    ("tell me a joke", "abstain", None, None),
    ("is it safe to fly", "abstain", None, None),
]
if len(sys.argv) > 1:
    CASES = __import__("cases2").CASES
score = {"right": 0, "asked": 0, "wrong-acted": 0, "refused": 0, "refused right": 0, "out of scope acted": 0}
for q, rec, metric, g in CASES:
    a = Agent(S, outdir="/home/claude/datanl/out_heldout")
    try:
        r = a.respond(q)
    except Exception as e:
        print("ERR  %-55s %s" % (q, e))
        score["wrong-acted"] += 1
        continue
    sp = r.get("spec") or {}
    if rec == "abstain":
        k = "refused right" if r["outcome"] in ("abstain",) else ("out of scope acted" if r["outcome"] == "act" else "asked")
    elif r["outcome"] == "act" or (r["outcome"] == "approve" and sp):
        ok = sp.get("recipe") == rec and (metric is None or sp.get("metric") == metric) and \
             (g is None or g in (sp.get("group"), sp.get("x"), sp.get("group2")))
        k = "right" if ok else "wrong-acted"
    elif r["outcome"] in ("ask", "approve"):
        k = "asked"
    else:
        k = "refused"
    score[k] += 1
    print("%-12s %-58s %-8s %s" % (k, q, r["outcome"], r.get("read") or r["say"][:70]))
print(score)

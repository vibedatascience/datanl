"""Every number the demo states, recomputed with plain pandas/scipy, independently of the recipes."""
import json
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("/home/claude/datanl/data/flights.csv")
log = {t["q"]: t["say"] for t in json.load(open("/home/claude/datanl/out/session.json"))}
checks = []


def check(name, mine, said_in, fmt):
    s = fmt % mine
    checks.append((name, s, s in log[said_in], said_in))


a = df.groupby("airline").dep_delay.mean()
check("Frontier mean dep delay", a["Frontier Airlines"], "average departure delay by airline", "%.1f min")
check("US Airways mean dep delay", a["US Airways"], "average departure delay by airline", "%.1f min")
check("overall mean dep delay", df.dep_delay.mean(), "average departure delay by airline", "%.1f min")
j = df[df.origin == "JFK"].groupby("airline").dep_delay.mean()
check("JFK Endeavor", j["Endeavor Air"], "now only for JFK", "%.1f min")
m = df.assign(m=pd.to_datetime(df.date).dt.month).groupby("m").arr_delay.mean()
check("July arr delay", m[7], "arrival", "%.1f min")
check("Sep arr delay", m[9], "arrival", "%.1f min")
jfk, lga = df[df.origin == "JFK"].arr_delay.dropna(), df[df.origin == "LGA"].arr_delay.dropna()
check("LGA-JFK gap", lga.mean() - jfk.mean(), "compare arrival delays between JFK and LaGuardia", "%.2f min")
check("Welch p", stats.ttest_ind(lga, jfk, equal_var=False).pvalue, "compare arrival delays between JFK and LaGuardia", "p = %.3f")
u = df[df.airline == "United Airlines"].late.dropna().mean() * 100
o = df[df.airline != "United Airlines"].late.dropna().mean() * 100
check("United late %", u, "is united worse than others at arriving late", "%.1f%%")
check("others late %", o, "is united worse than others at arriving late", "%.1f%%")
check("ORD flights", (df.dest == "ORD").sum(), "top 10 destinations by number of flights", "%d")
check("median air time", df.air_time.median(), "what's the distribution of air time", "Median %.0f min")
p = df[["distance", "air_time"]].dropna()
check("r distance-air time", stats.pearsonr(p.distance, p.air_time)[0], "relationship between distance and air time", "r = %.2f")
check("slope per 100 mi", stats.linregress(p.distance, p.air_time).slope * 100, "relationship between distance and air time", "%.1f min more")
h = df[(df.hour == 19) & (df.month == 7)].dep_delay.mean()
check("hour 19 July", h, "average departure delay by hour and month", "%.1f min")
uj = df[(df.airline == "United Airlines") & (df.month == 7)].dep_delay.dropna()
check("United July mean", uj.mean(), "avrage dep delay for united in july", "%.1f min")
check("United July n", len(uj), "avrage dep delay for united in july", "%d")
w = df.groupby("weekday").late.mean() * 100
check("Thursday late %", w["Thursday"], "share of late flights by weekday", "%.1f%%")
check("Saturday late %", w["Saturday"], "share of late flights by weekday", "%.1f%%")

for name, s, ok, q in checks:
    print("%-4s %-26s %-14s  in: %s" % ("OK" if ok else "MISS", name, s, q))
print("%d of %d numbers match" % (sum(c[2] for c in checks), len(checks)))

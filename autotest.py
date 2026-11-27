"""Hand-written words file vs the automatic one, on the same questions (task: does a raw CSV answer like a curated one?)"""
import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "/home/claude/datanl")
from datanl.schema import Schema
from datanl.agent import Agent
import blind, heldout, cases2

def try_lines(n):
    s = open("data/%s.words.md" % n).read()
    return [l[2:].strip() for l in s.split("## Try")[1].strip().splitlines() if l.startswith("- ")]

def reading(S, q):
    r = Agent(S, outdir="/tmp/at").respond(q)
    return r["outcome"], (r.get("spec") or {}).get("recipe"), r.get("read") or r["say"][:60]

for n in ["cholesterol_mortality", "flights"]:
    hand = Schema("data/%s.csv" % n, "data/%s.words.md" % n)
    auto = Schema("/tmp/handfree/%s.csv" % n)
    qs = try_lines(n)
    if n == "cholesterol_mortality":
        qs += [q for q, e in blind.SETS["cholesterol_mortality"]]
    else:
        qs += [c[0] for c in heldout.CASES] if hasattr(heldout, "CASES") and heldout.CASES else []
        qs += [c[0] for c in cases2.CASES]
    same = recipe_same = 0
    for q in qs:
        h, a = reading(hand, q), reading(auto, q)
        same += h == a
        recipe_same += h[:2] == a[:2]
        if h[:2] != a[:2]:
            print("   %-52s hand: %-8s %-12s auto: %-8s %-12s %s" % (q[:52], h[0], h[1], a[0], a[1], a[2][:55]))
    print("%s: %d questions; same outcome and recipe with the automatic words file: %d (%.0f%%)" % (n, len(qs), recipe_same, 100 * recipe_same / len(qs)))

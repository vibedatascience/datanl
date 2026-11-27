"""python3 usecases.py [dataset ...] → the 100 use cases of datanl/catalog.py on each dataset, scored.
right: acted (or asked approval) with the expected recipe; asked: a question instead; wrong: another recipe; crash.
A dataset is data/<name>.csv (words file optional) or any CSV path."""
import os
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datanl.agent import Agent
from datanl.catalog import GUARDS, questions
from datanl.schema import Schema

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    csv = name if name.endswith(".csv") else os.path.join(HERE, "data", name + ".csv")
    words = csv[:-4] + ".words.md"
    return Schema(csv, words if os.path.exists(words) else None)


def run(name, verbose):
    S = load(name)
    score = {"right": 0, "asked": 0, "wrong": 0, "crash": 0}
    bad = []
    t0 = time.time()
    for group, q, exp in questions(S):
        a = Agent(S, outdir="/tmp/uc")
        try:
            r = a.respond(q)
            got = (r.get("spec") or {}).get("recipe")
            if r["outcome"] in ("act", "approve") and got in exp.split("|"):
                k = "right"
            elif r["outcome"] in ("ask",):
                k = "asked"
            else:
                k = "wrong"
        except Exception as e:
            k, got, r = "crash", type(e).__name__, {"say": traceback.format_exc().strip().splitlines()[-1]}
        score[k] += 1
        if k != "right":
            bad.append((k, q, exp, got, r.get("say", "")[:90]))
    guards_ok = 0
    for q, exp in GUARDS:
        r = Agent(S, outdir="/tmp/uc").respond(q)
        guards_ok += r["outcome"] == exp or (exp == "ask" and r["outcome"] in ("ask", "abstain"))
        if not (r["outcome"] == exp or (exp == "ask" and r["outcome"] in ("ask", "abstain"))):
            bad.append(("guard", q, exp, r["outcome"], r["say"][:90]))
    n = sum(score.values())
    print("%-28s %3d cases  right %3d  asked %2d  wrong %2d  crash %2d  guards %d/%d  (%.0fs)" % (
        os.path.basename(name), n, score["right"], score["asked"], score["wrong"], score["crash"], guards_ok, len(GUARDS), time.time() - t0))
    if verbose:
        for b in bad:
            print("   %-6s %-50s want %-18s got %-12s %s" % b)
    return score


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "-v"]
    for name in args or ["cholesterol_mortality", "flights", "ai_salary_majors", "ikea_seating"]:
        run(name, "-v" in sys.argv)

"""Typo stress test: every use case of datanl/catalog.py on every dataset, with typos made the way people make them.
A noisy question passes if it gets the same recipe as the clean one, or asks instead of acting (never a wrong act).
python3 typos.py [dataset ...]"""
import random, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/datanl")
from datanl.agent import Agent
from datanl.catalog import questions
from usecases import load

KB = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
POS = {c: (r, i) for r, row in enumerate(KB) for i, c in enumerate(row)}
NEAR = {c: [d for d in POS if d != c and abs(POS[d][0] - POS[c][0]) <= 1 and abs(POS[d][1] - POS[c][1]) <= 1] for c in POS}


def noise(word, kind, rng):
    if len(word) < 4 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 1)
    if kind == "neighbour":
        return word[:i] + rng.choice(NEAR.get(word[i], [word[i]]) or [word[i]]) + word[i + 1:]
    if kind == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == "drop":
        return word[:i] + word[i + 1:]
    if kind == "double":
        return word[:i] + word[i] + word[i:]
    if kind == "stretch":
        return word + word[-1] * 3
    return word


def variants(q, rng):
    words = q.split()
    long_ = [i for i, w in enumerate(words) if len(w) >= 5 and w.isalpha()]
    out = []
    for kind in ("neighbour", "swap", "drop", "double", "stretch"):
        if long_:
            w = list(words); i = rng.choice(long_); w[i] = noise(w[i], kind, rng); out.append((kind, " ".join(w)))
    if len(long_) >= 2:
        w = list(words)
        for i in rng.sample(long_, 2):
            w[i] = noise(w[i], rng.choice(["neighbour", "swap", "drop"]), rng)
        out.append(("two typos", " ".join(w)))
    if len(words) >= 2:
        i = rng.randrange(len(words) - 1)
        out.append(("joined", " ".join(words[:i] + [words[i] + words[i + 1]] + words[i + 2:])))
    return [(k, v) for k, v in out if v != q]


def run(name, verbose):
    S = load(name)
    rng = random.Random(int(__import__("os").environ.get("SEED", "7")))
    tally = {}
    for group, q, exp in questions(S):
        clean = Agent(S, outdir="/tmp/ty").respond(q)
        want = (clean.get("spec") or {}).get("recipe") if clean["outcome"] in ("act", "approve") else clean["outcome"]
        for kind, v in variants(q, rng):
            try:
                r = Agent(S, outdir="/tmp/ty").respond(v)
                got = (r.get("spec") or {}).get("recipe") if r["outcome"] in ("act", "approve") else r["outcome"]
            except Exception as e:
                got, r = "crash", {"outcome": "crash", "say": str(e)}
            k = "same" if got == want else "asked" if r["outcome"] in ("ask", "abstain") else "wrong"
            t = tally.setdefault(kind, {"same": 0, "asked": 0, "wrong": 0})
            t[k] += 1
            if k == "wrong" and verbose:
                print("   WRONG %-10s %-48s want %-12s got %s" % (kind, v, want, got))
    tot = {k: sum(t[k] for t in tally.values()) for k in ("same", "asked", "wrong")}
    n = sum(tot.values())
    print("%-24s %4d noisy questions: same answer %4d (%.0f%%), asked %3d, wrong %3d   by kind: %s" % (
        name, n, tot["same"], 100 * tot["same"] / n, tot["asked"], tot["wrong"],
        ", ".join("%s %d/%d" % (k, t["same"], sum(t.values())) for k, t in tally.items())))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "-v"]
    for name in args or ["cholesterol_mortality", "flights", "ai_salary_majors", "ikea_seating"]:
        run(name, "-v" in sys.argv)

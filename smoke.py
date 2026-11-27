import sys, time, traceback
sys.path.insert(0, "/home/claude/datanl")
from datanl.schema import Schema
from datanl.agent import Agent

import os
D = os.environ.get("DATA", "flights")
S = Schema("/home/claude/datanl/data/%s.csv" % D, "/home/claude/datanl/data/%s.words.md" % D)

a = Agent(S, outdir="/home/claude/datanl/out_smoke")
qs = [l.rstrip("\n") for l in open(sys.argv[1])]
for q in qs:
    if not q.strip():
        a.last = None
        a.pending = None
        print("-- new conversation")
        continue
    t = time.time()
    try:
        r = a.respond(q)
    except Exception:
        print("Q:", q)
        traceback.print_exc()
        continue
    print("Q: %-55s [%s] %.1fs" % (q, r["outcome"], time.time() - t))
    if r.get("read"):
        print("   read:", r["read"])
    print("   say:", r["say"][:300])
    if r.get("chips"):
        print("   chips:", r["chips"])

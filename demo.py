"""python3 demo.py → out/demo.html: a real session with DataNL on the NYC flights data, every turn as it ran."""
import base64
import html
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datanl.agent import Agent
from datanl.schema import Schema

HERE = os.path.dirname(os.path.abspath(__file__))
SESSION = [
    ["what's in this data"],
    ["average departure delay by airline", "now only for JFK"],
    ["how has the delay changed over the year", "arrival"],
    ["compare arrival delays between JFK and LaGuardia"],
    ["is united worse than others at arriving late"],
    ["top 10 destinations by number of flights"],
    ["what's the distribution of air time"],
    ["relationship between distance and air time"],
    ["average departure delay by hour and month"],
    ["avrage dep delay for united in july"],
    ["does rain cause delays", "departure", "yes"],
    ["what drives arrival delay", "yes"],
    ["what predicts a flight being late", "yes"],
    ["share of late flights by weekday"],
    ["what's the weather tomorrow"],
]


def img(path):
    return "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()


def table_html(df, rows=12):
    if df is None:
        return ""
    d = df.head(rows)
    head = "".join("<th>%s</th>" % html.escape(str(c)) for c in d.columns)
    body = "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % html.escape(fmt_cell(v)) for v in r) for r in d.itertuples(index=False))
    more = "<div class=more>%d of %d rows</div>" % (len(d), len(df)) if len(df) > rows else ""
    return "<table><thead><tr>%s</tr></thead><tbody>%s</tbody></table>%s" % (head, body, more)


def fmt_cell(v):
    if isinstance(v, float):
        return "" if v != v else ("%.2f" % v if abs(v) < 1000 else f"{v:,.0f}")
    if isinstance(v, int) and abs(v) >= 1000:
        return f"{v:,}"
    return str(v)


def main():
    S = Schema(os.path.join(HERE, "data/flights.csv"), os.path.join(HERE, "data/flights.words.md"))
    out = os.path.join(HERE, "out")
    a = Agent(S, outdir=out)
    turns, log = [], []
    for conv in SESSION:
        a.last, a.pending = None, None
        for q in conv:
            t0 = time.time()
            r = a.respond(q)
            r["ms"] = int(1000 * (time.time() - t0))
            turns.append((q, r, conv.index(q) > 0))
            log.append({"q": q, "outcome": r["outcome"], "read": r.get("read"), "say": r["say"], "ms": r["ms"]})
            print("%-50s %-8s %5d ms  %s" % (q, r["outcome"], r["ms"], r["say"][:90]))
    json.dump(log, open(os.path.join(out, "session.json"), "w"), indent=1)
    rows = []
    for q, r, cont in turns:
        oc = r["outcome"]
        chips = "".join("<span class=chip>%s</span>" % html.escape(c) for c in r.get("chips", []))
        typos = " ".join("<span class=typo>%s &rarr; %s</span>" % (html.escape(a_), html.escape(b)) for a_, b in r.get("typos", []))
        left = ["<div class=q><span class='oc %s'>%s</span>%s</div>" % (oc, oc, html.escape(q))]
        if r.get("read"):
            left.append("<div class=read>read as: %s %s</div>" % (html.escape(r["read"]), typos))
        left.append("<div class=say>%s</div>%s" % (html.escape(r["say"]), ("<div class=chips>%s</div>" % chips) if chips else ""))
        if oc == "act":
            left.append(table_html(r.get("table")))
            if r.get("table2") is not None:
                left.append(table_html(r["table2"], rows=10))
            meth = "".join("<tr><td>%s</td><td>%s</td></tr>" % (html.escape(str(k)), html.escape(str(v))) for k, v in r.get("method", []))
            left.append("<details><summary>code that ran (%d ms) and method</summary><pre>%s</pre><table class=meth>%s</table></details>"
                        % (r["ms"], html.escape(r["code"]), meth))
        right = "<img src='%s' alt='%s'>" % (img(r["chart"]), html.escape(r["title"])) if oc == "act" and r.get("chart") else ""
        cls = "turn" + (" cont" if cont else "") + ("" if right else " small")
        rows.append("<section class='%s'><div class=l>%s</div>%s</section>" % (cls, "".join(left), ("<div class=r>%s</div>" % right) if right else ""))
    counts = {k: sum(1 for _, r, _ in turns if r["outcome"] == k) for k in ("act", "ask", "approve", "abstain")}
    page = open(os.path.join(HERE, "page.html")).read()
    page = page.replace("{{TURNS}}", "\n".join(rows)).replace("{{N}}", f"{len(S.df):,}").replace("{{COUNTS}}", " ".join(
        "<span class='oc %s'>%s %d</span>" % (k, k, v) for k, v in counts.items()))
    open(os.path.join(out, "demo.html"), "w").write(page)
    print("wrote out/demo.html", counts)


if __name__ == "__main__":
    main()

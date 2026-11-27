"""A question read into a spec: which recipe, on which columns, with which filters.

No model and no generated code. Four looks, as in TermNL:
  1. words      the question cut into words; a typo one letter from exactly one known word is read as it
  2. phrases    the longest phrases the dataset's words file knows: columns, values, rows ("flights")
  3. cues       the words that name a recipe ("over time", "compare", "what drives") and an aggregation
  4. slots      columns put where the recipe needs them: the metric, the group, the x, the filters
What is not known is kept: the agent asks about it instead of guessing.
"""
import os
import re

# real English words are never "corrected" into a data word ("heart" is not a typo of "heat")
ENGLISH = set(open(os.path.join(os.path.dirname(__file__), "english.txt")).read().split())

MONTHS = {}

# the words that name a recipe; the first that matches wins, so the order matters
CUES = [
    ("causal", ["cause", "causes", "caused", "causing", "because of"]),
    ("describe", ["describe", "overview", "what s in", "whats in", "what is in", "columns", "what data", "tell me about the data", "summarize the data"]),
    ("model", ["what drives", "drives", "drivers", "driver", "predict", "predicts", "predicting", "explain", "explains",
               "factors", "regression", "model", "what affects", "what makes", "biggest influence"]),
    ("relationship", ["relationship", "relation", "correlation", "correlate", "correlated", "correlates", "related", "relate", "against",
                      "affect", "affects", "impact", "impacts", "effect of", "influence", "go with", "goes with", "link", "linked"]),
    ("distribution", ["distribution", "distributed", "spread", "histogram", "range of", "how varied"]),
    ("compare", ["later than", "earlier than", "worse than", "better than", "slower than", "faster than", "longer than usual",
                 "compare", "comparison", "different", "difference", "differ", "differs", "versus", "vs", "better", "worse",
                 "than others", "than the rest"]),
    ("trend", ["over time", "over the year", "trend", "trends", "changed", "change", "changes", "monthly", "weekly", "daily",
               "by date", "by week", "by day", "season", "seasonal", "through the year", "across the year", "each month"]),
    ("top", ["most common", "least common", "common", "frequent", "busy", "quietest", "popular", "top", "most", "highest", "lowest", "worst", "best", "busiest", "least", "fewest", "rank", "ranking", "biggest", "smallest"]),
]
AGGS = [
    ("count", ["how many", "number of", "count", "counts"]),
    ("median", ["median", "typical", "typically"]),
    ("sum", ["total", "sum", "altogether"]),
    ("max", ["maximum", "max", "longest", "largest"]),
    ("min", ["minimum", "min", "shortest"]),
    ("mean", ["average", "avg", "mean", "averages", "on average", "rate", "share", "percent", "percentage", "proportion"]),
]
GRAINS = {"daily": "D", "by day": "D", "by date": "D", "per day": "D", "each day": "D", "weekly": "W", "by week": "W", "per week": "W",
          "monthly": "MS", "by month": "MS", "per month": "MS", "each month": "MS"}
BY = {"by", "per", "across", "each", "every", "for each", "for every", "broken down by", "split by"}
NOT = {"excluding", "except", "without", "not", "other than", "besides"}
OVER = {"over", "above", "more than", "greater than", "longer than", "at least", "bigger than", "higher than"}
UNDER = {"under", "below", "less than", "shorter than", "at most", "smaller than", "lower than"}
# things people ask a computer to do that are not analysis: refused, as TermNL's out-of-scope list
FUTURE = {"will", "forecast", "future", "tomorrow", "next"}  # the data is the past: no forecasts
BUSY = {"busiest", "busy", "quietest", "popular", "common", "frequent"}  # these rank by count
DO = {"book", "buy", "reserve", "purchase", "cancel", "email", "send", "call", "delete", "remove", "write", "order", "joke", "poem"}
FOLLOW = {"now", "only", "instead", "what about", "how about", "and", "just", "also", "same", "then"}
SMALL = set("""a an the of for in on to is are was were be been what which who how does do did show me give tell
list see find get i my we our you your it its this that these those there please can could would should with from at
their they them people who whom whose has have had having am being been were
and or s data dataset table about any some all overall look like by per each every between across vs versus
across than much many there kind sort type one ones value values whole year 2013 nyc new york get let s plot chart
graph draw visualize visualise also just only now then here when where why okay ok hey hi so up out into""".split())


def tokenize(text):
    return re.findall(r"\d+(?:\.\d+)?|[a-z0-9]+", text.lower().replace("'", " "))


def edits1(a, b):
    """a and b one edit apart: one letter added, removed, changed, or two neighbours swapped"""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
    s, l = (a, b) if len(a) < len(b) else (b, a)
    return any(l[:i] + l[i + 1:] == s for i in range(len(l)))


class Parser:
    def __init__(self, schema):
        self.s = schema
        self.cue_phrases = {}
        for intent, ws in CUES:
            for w in ws:
                self.cue_phrases.setdefault(tuple(tokenize(w)), ("cue", intent))
        for agg, ws in AGGS:
            for w in ws:
                self.cue_phrases.setdefault(tuple(tokenize(w)), ("agg", agg))
        for w, g in GRAINS.items():
            self.cue_phrases.setdefault(tuple(tokenize(w)), ("grain", g))
        for group, kind in ((BY, "by"), (NOT, "not"), (OVER, "over"), (UNDER, "under"), (FOLLOW, "follow")):
            for w in group:
                self.cue_phrases.setdefault(tuple(tokenize(w)), (kind,))
        self.vocab = {w for p in list(schema.phrases) + list(self.cue_phrases) for w in p} | SMALL | DO | FUTURE | BUSY

    def fix_typos(self, toks):
        out, notes = [], []
        for t in toks:
            if t in self.vocab or len(t) < 4 or t.isdigit() or t in ENGLISH:
                out.append(t)
                continue
            near = [v for v in self.vocab if len(v) >= 4 and edits1(t, v)]
            if len(near) == 1:
                notes.append((t, near[0]))
                out.append(near[0])
            else:
                out.append(t)
        return out, notes

    def scan(self, toks):
        """longest phrases first, left to right → [(start, end, meaning)]"""
        found, i = [], 0
        while i < len(toks):
            hit = None
            for n in range(min(5, len(toks) - i), 0, -1):
                p = tuple(toks[i:i + n])
                # the data's own words win over cue words ("late" is a column here, not a cue)
                m = self.s.phrases.get(p) or self.cue_phrases.get(p)
                if m:
                    hit = (i, i + n, m)
                    break
            if hit:
                found.append(hit)
                i = hit[1]
            else:
                found.append((i, i + 1, ("word", toks[i])))
                i += 1
        return found

    def read(self, text):
        toks, notes = self.fix_typos(tokenize(text))
        parts = self.scan(toks)
        r = {"text": text, "typos": notes, "intents": [], "agg": None, "grain": None, "cols": [], "vals": [], "amb": [],
             "filters": [], "rows": False, "n": None, "do": [], "future": False, "unknown": [], "follow": False, "by": [], "order": "desc"}
        prev = None
        for k, (i, j, m) in enumerate(parts):
            kind = m[0]
            before = parts[k - 1][2] if k else None
            if kind == "cue":
                r["intents"].append(m[1])
                if set(toks[i:j]) & BUSY:
                    r["rows"] = True
                if m[1] == "top" and toks[i] in ("lowest", "least", "fewest", "best", "smallest", "shortest"):
                    r["order"] = "asc"
            elif kind == "agg":
                r["agg"] = r["agg"] or m[1]
            elif kind == "grain":
                r["grain"] = m[1]
            elif kind == "col":
                col = m[1]
                after_by = before is not None and before[0] == "by"
                # "by hour and month": a column joined by "and" to a by-column is a by-column too
                if before is not None and before[0] == "follow" and toks[parts[k - 1][0]] == "and" and k >= 2 \
                        and parts[k - 2][2][0] == "col" and parts[k - 2][2][1] in r["by"]:
                    after_by = True
                r["cols"].append((col, after_by))
                if after_by:
                    r["by"].append(col)
                # "distance over 1000", "flights longer than 1000 miles"
                if k + 2 < len(parts) and parts[k + 1][2][0] in ("over", "under") and parts[k + 2][2][0] == "word" \
                        and re.fullmatch(r"\d+(\.\d+)?", parts[k + 2][2][1]):
                    r["filters"].append((col, ">" if parts[k + 1][2][0] == "over" else "<", float(parts[k + 2][2][1])))
            elif kind == "val":
                neg = before is not None and before[0] == "not"
                r["vals"].append((m[1], m[2], neg))
            elif kind == "amb":
                r["amb"].append((" ".join(toks[i:j]), m[1]))
            elif kind == "rows":
                r["rows"] = True
            elif kind == "follow":
                r["follow"] = True
            elif kind in ("over", "under") and k + 1 < len(parts) and parts[k + 1][2][0] == "word" \
                    and re.fullmatch(r"\d+(\.\d+)?", parts[k + 1][2][1]):
                # "over 1000 miles": the column comes after the number
                nxt = parts[k + 2][2] if k + 2 < len(parts) else None
                if nxt and nxt[0] == "col":
                    r["filters"].append((nxt[1], ">" if kind == "over" else "<", float(parts[k + 1][2][1])))
            elif kind == "word":
                w = m[1]
                after = parts[k + 1][2] if k + 1 < len(parts) else None
                if w in DO:
                    r["do"].append(w)
                if w in FUTURE:
                    r["future"] = True
                if w.isdigit() and before is not None and before[0] == "cue" and before[1] == "top":
                    r["n"] = int(w)
                elif w.isdigit() and int(w) <= 50 and after is not None and after[0] == "col" and not r["filters"]:
                    r["n"] = int(w)  # "5 airlines with the fewest flights"
                    r["intents"].append("top")
                elif w.isdigit():
                    pass
                elif w not in SMALL:
                    r["unknown"].append(w)
            prev = m
        # "in their 50s", "people in their 60s": a decade of the age column, when the data has one
        for mt in re.finditer(r"\b(\d)0\s*s\b", " ".join(toks)):
            age = next((c for c in self.s.df.columns if c.lower() == "age"), None)
            if age:
                lo_ = int(mt.group(1)) * 10
                r["filters"] += [(age, ">=", float(lo_)), (age, "<", float(lo_ + 10))]
                r["unknown"] = [w for w in r["unknown"] if w != "s"]
        # a follow-up starts with its word ("now by origin", "what about arrival delay"); "instead" may come last
        r["follow_start"] = bool(parts) and parts[0][2][0] == "follow" or "instead" in toks
        # a filter's own column is not a metric ("distance over 1000")
        fcols = {f[0] for f in r["filters"]}
        r["cols"] = [(c, b) for c, b in r["cols"] if c not in fcols or b]
        return r

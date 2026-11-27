"""The conversation: a question becomes a spec, and the spec one of four outcomes, as in TermNL.

  act      understood, every slot filled, nothing to approve: the recipe runs
  ask      a slot is missing or ambiguous ("Which delay?"), or the reading is a guess: a question with chips
  approve  the recipe would change what it looks at (drop rows with missing values): yes first
  abstain  nothing in the question is about this data, or too few rows match

It keeps the question waiting and the last spec done, so "now only for JFK" and "what about arrival
delay" change the last answer instead of starting over."""
import copy
import os

from .eda import EDA
from .parse import Parser, tokenize
from .recipes import Recipes, where, run


class AllRecipes(EDA, Recipes):
    pass

YES = {"yes", "y", "yeah", "yep", "sure", "ok", "okay", "go", "go ahead", "do it", "please", "fine", "yes please"}
NO = {"no", "n", "nope", "cancel", "stop", "dont", "don t", "never mind"}
PRIORITY = ["causal", "map", "cluster", "model", "missing", "duplicates", "shape", "memory", "constant", "head", "tail",
            "sample", "outliers", "normality", "quantiles", "uniques", "crosstab", "box", "corr", "relationship", "distribution",
            "compare", "trend", "top", "rows", "counts", "stats", "columns", "profile"]
DATASET = {"map", "cluster", "missing", "duplicates", "shape", "columns", "memory", "constant", "head", "tail", "sample", "outliers",
           "uniques", "corr", "stats", "profile"}


class Agent:
    def __init__(self, schema, outdir="out"):
        self.S = schema
        self.p = Parser(schema)
        self.R = AllRecipes(schema)
        self.pending = None
        self.last = None
        self.outdir = outdir
        self.turn = 0
        os.makedirs(outdir, exist_ok=True)

    # ---- one turn

    def respond(self, text):
        self.turn += 1
        r = self.p.read(text)
        if self.pending:
            out = self.answer(r, text)
            if out is not None:
                return out
        elif " ".join(tokenize(text)) in YES | NO:
            return {"outcome": "abstain", "say": "Nothing is waiting for a yes or no. Ask a question about %s." % self.S.name}
        return self.handle(r)

    def answer(self, r, text):
        pend, self.pending = self.pending, None
        said = " ".join(tokenize(text))
        if pend["kind"] == "yesno":
            if said in YES:
                return self.act(pend["spec"], pend["r"], approved=True)
            if said in NO or said.startswith("no "):
                return {"outcome": "abstain", "say": "OK, I won't."}
            return None
        # a pick: a chip, a column the parser read, or words that are part of one option's label.
        # A full new question ("death rate by age") is not an answer: it is read as itself.
        if len(tokenize(text)) > 3 or pend["slot"] == "free":
            return None
        for label, value in pend["options"]:
            if said == " ".join(tokenize(label)):
                return self.fill(pend, value)
        cols = [c for c, _ in r["cols"]]
        for label, value in pend["options"]:
            if value in cols:
                return self.fill(pend, value)
        words = set(tokenize(text))
        hits = [(l, v) for l, v in pend["options"] if words and words <= set(tokenize(l))]
        if len(hits) == 1:
            return self.fill(pend, hits[0][1])
        return None

    def fill(self, pend, value):
        r = pend["r"]
        if pend["slot"] == "recipe":
            r["intents"] = r["intents"] + [value] if value != "summary" else r["intents"]
            if value == "summary":
                r["agg"] = r["agg"] or "mean"
            if value == "breakdown":
                r["by"] = r["by"] + [pend["by"]]
                r["cols"] = r["cols"] + [(pend["by"], True)]
        elif value == "__count":
            r["rows"] = True
            r.setdefault("filled", []).append(value)
        else:
            r["amb"] = [a for a in r["amb"] if value not in a[1]]
            r["cols"] = r["cols"] + [(value, False)]
            r.setdefault("filled", []).append(value)
        return self.handle(r)

    def ask(self, r, slot, question, options, **extra):
        self.pending = {"kind": "pick", "r": r, "slot": slot, "options": options, **extra}
        return {"outcome": "ask", "say": question, "chips": [l for l, _ in options]}

    # ---- reading → spec

    def handle(self, r):
        S = self.S
        if r["do"]:
            return {"outcome": "abstain", "say": "I only analyse %s; I can't %s anything." % (S.name, r["do"][0])}
        if r["future"]:
            return {"outcome": "abstain", "say": "%s is past data; I can show what happened, not forecast what will." % S.name}
        known = r["cols"] or r["vals"] or r["amb"] or r["rows"] or r["intents"] or r["filters"] or r["chart"]
        if not known:
            self.pending = {"kind": "pick", "r": r, "slot": "free", "options": []}
            return {"outcome": "abstain", "unknown": r["unknown"], "chips": self.starters(),
                    "say": "I didn't find a column or a kind of analysis in that. Tap one of these, or name a column of %s." % S.name}
        measures, groups, _ = self.parts(r)
        starts = r["follow_start"]
        complete = measures and (groups or r["intents"] or r["agg"])
        only_by = r["cols"] and all(after for _, after in r["cols"])  # "by sex", "and by race"
        only_filter = not r["cols"] and (r["vals"] or r["filters"])  # "only for women", "at JFK"
        follow = self.last is not None and not (set(r["intents"]) & DATASET) and not r["chart"] and (
            starts or (not r["intents"] and not r["agg"] and not r["rows"] and (only_by or only_filter)))
        if r["amb"]:
            phrase, cols = r["amb"][0]
            return self.ask(r, "metric", "Which %s?" % phrase, [(S.label(c), c) for c in cols])
        spec = self.merge(r) if follow else self.build(r)
        if isinstance(spec, dict) and "outcome" in spec:
            return spec
        return self.check(spec, r)

    def parts(self, r):
        S = self.S
        seen, measures, groups = set(), [], []
        for c, after_by in r["cols"]:
            if c in seen:
                continue
            seen.add(c)
            role = S.roles[c]
            others = [x for x, _ in r["cols"] if x != c and S.roles.get(x) in ("measure", "rate")]
            if c == S.timeline and after_by and role == "measure":
                continue  # "per year": the x of a trend, not a number to average
            if role == "measure" and after_by and others:
                groups.append(c)  # "death rate by age": a number after "by" is a group of ranges
            elif role in ("measure", "rate"):
                measures.append(c)
            elif role in ("category", "ordinal") or c in S.order:
                groups.append(c)
        vals = {}
        for c, v, neg in r["vals"]:
            vals.setdefault(c, []).append((v, neg))
        return measures, groups, vals

    def filters_from(self, r, vals, skip=()):
        f = []
        for c, vs in vals.items():
            if c in skip:
                continue
            pos = [v for v, neg in vs if not neg]
            for v, neg in vs:
                if neg:
                    f.append((c, "!=", v))
            if len(pos) == 1:
                f.append((c, "==", pos[0]))
            elif len(pos) > 1:
                f.append((c, "in", pos))
        return f + list(r["filters"])

    def starters(self):
        S = self.S
        m = (S.cols("measure") or S.cols("rate") or [None])[0]
        c = ([c for c in S.cols("category") if 1 < S.df[c].nunique() <= 20] or [None])[0]
        out = ["eda", "missing values", "summary statistics", "correlation matrix"]
        if m:
            out.append("distribution of %s" % S.label(m))
        if m and c:
            out.append("%s by %s" % (S.label(m), S.label(c)))
        return out

    def pick_cols(self, kinds, k=10):
        S = self.S
        cols = S.cols(*kinds)
        if "category" in kinds:
            cols = [c for c in cols if S.roles[c] != "category" or 1 < S.df[c].nunique() <= 60]
        return [(S.label(c), c) for c in cols][:k]

    def generic(self, r, measures, groups, vals, spec):
        """The questions any table answers (Kaggle EDA, ydata-profiling): no words file needed. → spec, an outcome, or None"""
        S = self.S
        I = [i for i in PRIORITY if i in r["intents"]]
        intent = I[0] if I else None
        free = [g for g in groups if g not in vals]
        cols = [c for c, _ in r["cols"]]
        f = self.filters_from(r, vals)
        n = r["n"]
        go = lambda recipe, **kw: dict(spec, recipe=recipe, filters=f, **kw)
        if intent in ("duplicates", "shape", "memory", "constant", "cluster", "map"):
            return go(intent)
        if intent == "missing":
            return go("missing", cols=cols or None)
        if intent in ("head", "tail", "sample"):
            return go(intent, n=n)
        if intent == "outliers":
            return go("outliers", metric=measures[0] if measures else None)
        if intent in ("normality", "quantiles"):
            if not measures:
                return self.ask(r, "metric", "Which number column?", self.pick_cols(("measure",)))
            return go(intent, metric=measures[0])
        if intent == "uniques":
            return go("uniques", cols=cols or None)
        if intent == "crosstab" or (intent == "corr" and len(free) >= 2 and not measures):
            if len(free) < 2:
                return self.ask(r, "group", "%s against which label column?" % (S.label(free[0]).capitalize() if free else "Which two columns? First"),
                                [(l, c) for l, c in self.pick_cols(("category",)) if c not in free])
            return go("crosstab", group=free[0], group2=free[1])
        if intent == "box":
            if not measures:
                return self.ask(r, "metric", "Box plot of which number?", self.pick_cols(("measure",)))
            return go("box", metric=measures[0], group=free[0] if free else None)
        if intent == "corr":
            if len(measures) >= 2:
                r["intents"] = ["relationship"]
                return None
            if measures and free:
                r["intents"] = ["compare"]
                return None
            if measures:
                return go("correlates", metric=measures[0])
            if not free:
                return go("corr")
        if intent == "rows" or (intent == "top" and not free and measures):
            return go("rows", metric=measures[0] if measures else None, n=n)
        if intent == "counts" and not (measures and S.roles[measures[0]] == "rate"):
            if len(free) >= 2:
                return go("crosstab", group=free[0], group2=free[1])
            if free:
                return go("counts", group=free[0])
            if measures:
                return go("distribution", metric=measures[0])
            return self.ask(r, "group", "Counts of which column?", self.pick_cols(("category",)))
        if S.timeline and S.timeline in r["by"] and intent in (None, "counts") and S.roles.get(S.timeline) == "measure":
            r["intents"] = ["trend"]  # "films per year": the timeline after "per" is a trend
            return None
        if intent == "compare" and not measures and " than " not in " %s " % r["text"].lower():
            two = [c for c, vs in vals.items() if len([v for v, n_ in vs if not n_]) >= 2]
            if two:  # "films vs tv": how many of each ("later than" asks about a number, so it asks which)
                return go("counts", group=two[0])
        if intent in ("stats", "profile", "columns") and not (measures or groups or vals or r["filters"]):
            return go("stats" if intent == "columns" and r["agg"] else intent)  # "mean of columns": describe()
        if intent in ("stats", "profile", "columns"):
            intent = None  # "describe age", "summary of price": the column's own summary below
        if intent == "compare" and not measures and len(free) >= 2:
            return go("crosstab", group=free[0], group2=free[1])  # "sex vs race": two labels
        if intent == "distribution" and not measures and free:
            return go("counts", group=free[0])
        if r["chart"] and not (set(r["intents"]) - {"stats", "profile", "counts"}):
            kind = r["chart"]
            if kind == "line":
                r["intents"] = ["trend"]
                return None
            if not (measures or free):
                opts = self.pick_cols(("category",) if kind == "bar" else ("measure",) if kind == "hist" else ("measure", "category"))
                return self.ask(r, "metric" if kind == "hist" else "group", "%s of which column?" % {"bar": "Bar chart", "hist": "Histogram"}.get(kind, "Chart"), opts)
            if len(measures) >= 2 and kind in ("plot",):
                r["intents"] = ["relationship"]
                return None
            if measures and free:
                return None  # a number by a label: the breakdown below
            if free:
                return go("counts", group=free[0]) if len(free) == 1 else go("crosstab", group=free[0], group2=free[1])
            if kind == "bar":
                return self.ask(r, "group", "Bar chart of %s by which label column?" % S.label(measures[0]), self.pick_cols(("category",)))
            return go("distribution", metric=measures[0])
        if intent is None and not r["agg"] and not r["filters"] and not vals:
            # a column on its own: its summary, chosen by type
            if len(measures) >= 2 and not free:
                r["intents"] = ["relationship"]
                return None
            if len(free) >= 2 and not measures:
                return go("crosstab", group=free[0], group2=free[1])
            if len(measures) == 1 and not free:
                return go("summary" if S.roles[measures[0]] == "rate" else "distribution", metric=measures[0])
            if len(free) == 1 and not measures and not r["rows"]:
                return go("counts", group=free[0])
            times = [c for c in cols if S.roles.get(c) == "time"]
            if times and not measures and not free:
                r["intents"] = ["trend"]
                return None
        return None

    def build(self, r):
        S = self.S
        measures, groups, vals = self.parts(r)
        pre = {"recipe": None, "metric": None, "agg": r["agg"] if r["agg"] not in (None, "count") else "mean", "group": None,
               "group2": None, "subset": None, "x": None, "X": None, "filters": [], "grain": r["grain"], "split": None,
               "n": r["n"], "order": r["order"]}
        g = self.generic(r, measures, groups, vals, pre)
        if g is not None:
            return g
        intent = next((i for i in PRIORITY if i in r["intents"] and i not in ("stats", "profile", "counts", "corr")), None)
        two = [c for c, vs in vals.items() if len([v for v, n in vs if not n]) >= 2]
        if intent is None and two and measures:
            intent = "compare"  # "are delta flights later than american": two values of one column are compared
        agg = r["agg"] or "mean"
        if agg in ("max", "min") and (intent == "top" or r["by"]):
            agg = "mean"  # "which airline has the longest delays": the highest average, not one extreme flight
        metric = None if agg == "count" else (measures[0] if measures else None)
        if agg == "count":
            agg = "mean"
        by = [c for c in r["by"] if c in groups]
        if r["grain"] == "MS" and intent != "trend" and "month" in S.roles and "month" not in by:
            by.append("month")  # "average temperature by month": the month column, not a time series
            groups.append("month")
        if agg in ("max", "min") and intent is None and [c for c in groups if c not in vals]:
            r["order"] = "desc" if agg == "max" else "asc"
            intent, agg = "top", "mean"  # "which airline has the longest delays": a ranking of averages
        spec = {"recipe": None, "metric": metric, "agg": agg, "group": None, "group2": None, "subset": None, "x": None,
                "X": None, "filters": [], "grain": r["grain"], "split": None, "n": r["n"], "order": r["order"]}

        if intent == "causal":
            target = [m for m in measures if m in S.outcomes] or measures[-1:]
            other = [m for m in measures if m not in target]
            if target and other:
                spec.update(recipe="breakdown" if S.roles[target[0]] == "rate" else "relationship", metric=target[0],
                            x=other[0], group=other[0] if S.roles[target[0]] == "rate" else None, filters=self.filters_from(r, vals))
                self.pending = {"kind": "yesno", "spec": spec, "r": r}
                return {"outcome": "ask", "chips": ["yes", "no"],
                        "say": "This data can show how %s and %s move together, not what causes what. Show how they go together?" % (
                            S.label(other[0]), S.label(target[0]))}
            return {"outcome": "abstain", "say": "This data can't show causes, only what goes together. Ask how two columns are related."}
        if intent == "model":
            y = next((m for m in measures if m in S.outcomes), measures[0] if measures else None)
            if y is None:
                return self.ask(r, "metric", "What should I explain?", [(S.label(c), c) for c in S.outcomes])
            given = [c for c in measures + groups if c != y]
            usable = lambda c: c in S.df.columns and S.df[c].isna().mean() <= 0.2  # mostly-empty columns only when named
            X = given or [c for c, role in S.roles.items() if c != y and c not in S.outcomes and usable(c) and
                          (role in ("measure", "ordinal") or (role == "category" and S.df[c].nunique() <= 20))]
            spec.update(recipe="model", metric=y, X=X, filters=self.filters_from(r, vals))
            return spec
        if intent == "relationship" and len(measures) < 2 and groups and measures:
            intent = "compare"
        if intent == "relationship" or (intent == "compare" and len(measures) >= 2 and not groups and not vals):
            if len(measures) < 2:
                have = measures[0] if measures else None
                opts = [(S.label(c), c) for c in S.cols("measure") if c != have]
                return self.ask(r, "metric", "%s and what?" % (S.label(have).capitalize() if have else "Which two columns"), opts)
            x, y = measures[0], measures[1]
            if x in S.outcomes and y not in S.outcomes:
                x, y = y, x
            if S.roles[y] == "rate":  # died vs cholesterol: the death rate in each range of cholesterol
                spec.update(recipe="breakdown", metric=y, group=x, filters=self.filters_from(r, vals))
                return spec
            spec.update(recipe="relationship", metric=y, x=x, filters=self.filters_from(r, vals))
            return spec
        if intent in ("distribution", "compare") and metric is None:
            return self.ask(r, "metric", "Which number?", [(S.label(c), c) for c in S.cols("measure", "rate")])
        if intent == "distribution" and not (by or (vals and False)):
            spec.update(recipe="distribution", filters=self.filters_from(r, vals))
            return spec
        if intent in ("compare", "distribution"):
            gcol = next((c for c, vs in vals.items() if len([v for v, n in vs if not n]) >= 1), None)
            if gcol:
                subset = [v for v, n in vals[gcol] if not n]
                spec.update(recipe="compare", group=gcol, subset=subset, filters=self.filters_from(r, vals, skip=(gcol,)))
                return spec
            g = (by or groups or [None])[0]
            if g is None:
                return self.ask(r, "group", "Compare %s across what?" % S.label(metric),
                                [(S.label(c), c) for c in S.cols("category") if S.df[c].nunique() <= 20])
            spec.update(recipe="compare", group=g, filters=self.filters_from(r, vals))
            return spec
        if intent == "trend":
            xo = next((c for c in by + groups if S.roles[c] == "ordinal" and c != "month"), None)
            split = next((c for c in by + groups if S.roles[c] == "category" and c not in vals and c != S.timeline), None)
            spec.update(recipe="trend", x=xo, split=split, filters=self.filters_from(r, vals))
            if xo is None and "month" in by + groups and not r["grain"]:
                spec["grain"] = "MS"
            return spec
        if intent == "top":
            g = next((c for c in groups if c not in vals), None)
            if g is None:
                return self.ask(r, "group", "Top what?", [(S.label(c), c) for c in S.cols("category")])
            if metric is None and not r["rows"] and r["agg"] != "count":
                return self.ask(r, "metric", "Most by what?", [("number of %s" % S.rows_word, "__count")] +
                                [(S.label(c), c) for c in S.cols("measure", "rate")][:6])
            spec.update(recipe="top", group=g, filters=self.filters_from(r, vals))
            return spec
        if len(by) >= 2:
            spec.update(recipe="heatmap", group=by[0], group2=by[1], filters=self.filters_from(r, vals))
            return spec
        g = (by or [c for c in groups if c not in vals] or [None])[0]
        if g is not None:
            spec.update(recipe="breakdown", group=g, filters=self.filters_from(r, vals))
            return spec
        if metric is None and not r["rows"] and r["agg"] != "count" and not vals and not r["filters"]:
            return self.ask(r, "metric", "Which column?", self.pick_cols(("measure", "rate", "category")))
        spec.update(recipe="summary", filters=self.filters_from(r, vals))
        return spec

    def merge(self, r):
        """a follow-up changes the last spec: a new number, a new group, a filter added or replaced"""
        S = self.S
        spec = copy.deepcopy(self.last)
        measures, groups, vals = self.parts(r)
        intent = next((i for i in PRIORITY if i in r["intents"]), None)
        if intent or r["agg"] == "count":
            fresh = self.build(dict(r, cols=r["cols"] + ([] if measures else [(spec["metric"], False)] if spec["metric"] else []),
                                    vals=r["vals"] + [(c, v, op == "!=") for c, op, v in spec["filters"] if op in ("==", "!=") and c not in vals]))
            return fresh
        if measures:
            spec["metric"] = measures[0]
        by = [c for c in r["by"] if c in groups] or [c for c in groups if c not in vals]
        if by:
            if spec["recipe"] == "trend":
                spec["split"] = by[0]
            elif spec["recipe"] in ("summary", "breakdown", "top", "compare"):
                spec["recipe"] = "breakdown" if spec["recipe"] == "summary" else spec["recipe"]
                spec["group"], spec["subset"] = by[0], None
        new = self.filters_from(r, vals)
        cols = {c for c, _, _ in new}
        spec["filters"] = [x for x in spec["filters"] if x[0] not in cols] + new
        return spec

    # ---- the gate, then the recipe

    def check(self, spec, r):
        S = self.S
        ns, _ = run(where(spec["filters"]), S, None)
        n = len(ns["d"])
        if n < (1 if spec["recipe"] in ("rows", "head", "tail", "sample", "counts", "shape", "columns", "missing", "duplicates") else 30):
            return {"outcome": "abstain", "say": "Only %d %s match %s: too few to say anything." % (n, S.rows_word, self.R.scope(spec["filters"])),
                    "spec": spec}
        m = spec.get("metric")
        if m and S.roles.get(m) == "rate" and spec["recipe"] in ("breakdown", "summary", "top", "trend") and ns["d"][m].nunique() <= 1:
            spec["metric"] = None  # "heart disease deaths by race": everyone in scope died, so count them
        if r.get("unsure"):  # a slip that could be two different words: ask with the reading, don't guess
            self.pending = {"kind": "yesno", "spec": spec, "r": r}
            return {"outcome": "ask", "chips": ["yes", "no"], "spec": spec,
                    "say": "I'm not sure what \u201c%s\u201d is. Do you mean: %s?" % ("\u201d, \u201c".join(r["unsure"]), self.words(spec))}
        sure = r["intents"] or r["agg"] or r["by"] or r["rows"] or r.get("filled") or r["follow"]
        if r["unknown"] and (not sure or len(set(r["unknown"])) >= 2):  # two words not understood: say so, don't guess
            self.pending = {"kind": "yesno", "spec": spec, "r": r}
            return {"outcome": "ask", "chips": ["yes", "no"], "spec": spec,
                    "say": "I don't know %s. Do you mean: %s?" % (", ".join("“%s”" % w for w in r["unknown"]), self.words(spec))}
        if spec["recipe"] == "model":
            cols = [spec["metric"]] + spec["X"]
            miss = int(ns["d"][cols].isna().any(axis=1).sum())
            if miss / n > 0.01 and not r.get("approved"):
                r["approved"] = True
                self.pending = {"kind": "yesno", "spec": spec, "r": r}
                return {"outcome": "approve", "chips": ["yes", "no"], "spec": spec,
                        "say": "To fit this I drop %s %s (%.1f%%) that have a missing value. Go ahead?" % (f"{miss:,}", S.rows_word, 100 * miss / n)}
        return self.act(spec, r)

    def binned(self, spec):
        """group columns that are numbers become ordered ranges, made inside the recipe's code"""
        S, spec["bins"] = self.S, dict(spec.get("bins") or {})  # a follow-up keeps the last answer's ranges
        for k in ("group", "group2", "split"):
            c = spec.get(k)
            if c and c in S.df.columns and S.roles.get(c) == "measure":
                v = S.virtual(c)
                spec[k] = v
                spec["bins"][v] = (c, S.bins.get(c))
        return spec

    def act(self, spec, r, approved=False):
        path = os.path.join(self.outdir, "turn%02d_%s.png" % (self.turn, spec["recipe"]))
        spec = self.binned(spec)
        self.R.bins = spec["bins"]
        out = getattr(self.R, spec["recipe"])(spec, path)
        out["method"] = list(out.get("method", [])) + [("caution", c) for c in self.S.caution]
        self.last = spec
        out.update(outcome="abstain" if out.get("nothing") else "act", spec=spec, say=out["answer"], read=self.words(spec), typos=r.get("typos", []))
        return out

    def words(self, spec):
        """the spec in one line: what was understood, in the data's own names"""
        S = self.S
        m = spec.get("metric")
        if spec["recipe"] in ("map", "profile", "columns", "shape", "duplicates", "memory", "constant", "corr", "cluster", "stats",
                              "head", "tail", "sample", "missing", "uniques", "outliers", "counts", "quantiles", "normality",
                              "box", "rows", "crosstab", "correlates"):
            what = spec["recipe"] + "".join(" " + str(spec[k]) for k in ("metric", "group", "group2") if spec.get(k)) + \
                (" of " + ", ".join(spec["cols"]) if spec.get("cols") else "")
            if spec.get("filters"):
                what += "  where " + " and ".join("%s %s %r" % (c, op, v if not hasattr(v, "item") else v.item()) for c, op, v in spec["filters"])
            return what
        what = {"describe": "describe the columns", "model": "explain %s with %s" % (m, ", ".join(spec.get("X") or [])),
                "relationship": "relationship of %s with %s" % (m, spec.get("x")),
                "distribution": "distribution of %s" % m, "summary": ("%s of %s" % (spec["agg"], m)) if m else "count rows",
                "compare": "compare %s across %s%s" % (m, spec.get("group"), (" = " + " | ".join(map(str, spec["subset"]))) if spec.get("subset") else ""),
                "breakdown": "%s by %s" % (("%s of %s" % (spec["agg"], m)) if m else "count", spec.get("group")),
                "top": "top %s %s by %s" % (spec.get("n") or 10, spec.get("group"), ("%s of %s" % (spec["agg"], m)) if m else "count"),
                "trend": "%s over %s%s" % (("%s of %s" % (spec["agg"], m)) if m else "count", spec.get("x") or (
                    "%s (%s)" % (S.cols("time")[0], spec.get("grain") or "MS") if S.cols("time") else S.timeline),
                                          (" split by " + spec["split"]) if spec.get("split") else ""),
                "heatmap": "%s by %s x %s" % (("%s of %s" % (spec["agg"], m)) if m else "count", spec.get("group"), spec.get("group2"))}[spec["recipe"]]
        if spec.get("filters"):
            what += "  where " + " and ".join("%s %s %r" % (c, op, v if not hasattr(v, "item") else v.item()) for c, op, v in spec["filters"])
        return what

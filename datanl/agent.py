"""The conversation: a question becomes a spec, and the spec one of four outcomes, as in TermNL.

  act      understood, every slot filled, nothing to approve: the recipe runs
  ask      a slot is missing or ambiguous ("Which delay?"), or the reading is a guess: a question with chips
  approve  the recipe would change what it looks at (drop rows with missing values): yes first
  abstain  nothing in the question is about this data, or too few rows match

It keeps the question waiting and the last spec done, so "now only for JFK" and "what about arrival
delay" change the last answer instead of starting over."""
import copy
import os

from .parse import Parser, tokenize
from .recipes import Recipes, where, run

YES = {"yes", "y", "yeah", "yep", "sure", "ok", "okay", "go", "go ahead", "do it", "please", "fine", "yes please"}
NO = {"no", "n", "nope", "cancel", "stop", "dont", "don t", "never mind"}
PRIORITY = ["causal", "describe", "model", "relationship", "distribution", "compare", "trend", "top"]


class Agent:
    def __init__(self, schema, outdir="out"):
        self.S = schema
        self.p = Parser(schema)
        self.R = Recipes(schema)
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
        if len(tokenize(text)) > 3:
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
        known = r["cols"] or r["vals"] or r["amb"] or r["rows"] or r["intents"] or r["filters"]
        if not known:
            return {"outcome": "abstain", "say": "I can only answer questions about %s: %s. Try: average %s by %s." % (
                S.name, (S.about.split(".")[0][0].lower() if not S.about[1:2].isupper() else S.about[0]) + S.about.split(".")[0][1:], S.label(S.cols("measure")[0]), S.label(S.cols("category")[1])),
                "unknown": r["unknown"]}
        measures, groups, _ = self.parts(r)
        starts = r["follow_start"]
        complete = measures and (groups or r["intents"] or r["agg"])
        follow = self.last is not None and "describe" not in r["intents"] and (
            starts or (not complete and not r["intents"] and not r["agg"] and not r["rows"]))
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
            if role == "measure" and after_by and c not in [m for m in measures]:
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

    def build(self, r):
        S = self.S
        measures, groups, vals = self.parts(r)
        intent = next((i for i in PRIORITY if i in r["intents"]), None)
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
        if intent == "describe" and not measures:
            spec["recipe"] = "describe"
            return spec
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
                return self.ask(r, "metric", "Best by what?", [(S.label(c), c) for c in S.cols("measure", "rate")][:6])
            spec.update(recipe="top", group=g, filters=self.filters_from(r, vals))
            return spec
        if len(by) >= 2:
            spec.update(recipe="heatmap", group=by[0], group2=by[1], filters=self.filters_from(r, vals))
            return spec
        g = (by or [c for c in groups if c not in vals] or [None])[0]
        if g is not None:
            spec.update(recipe="breakdown", group=g, filters=self.filters_from(r, vals))
            return spec
        if metric is not None and not r["agg"] and not vals and not r["filters"]:
            g0 = S.cols("category")[0]
            return self.ask(r, "recipe", "What about %s?" % S.label(metric),
                            [("average", "summary"), ("by %s" % S.label(g0), "breakdown"), ("over time", "trend"),
                             ("distribution", "distribution")], by=g0)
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
        if n < 30:
            return {"outcome": "abstain", "say": "Only %d %s match %s: too few to say anything." % (n, S.rows_word, self.R.scope(spec["filters"])),
                    "spec": spec}
        m = spec.get("metric")
        if m and S.roles.get(m) == "rate" and spec["recipe"] in ("breakdown", "summary", "top", "trend") and ns["d"][m].nunique() <= 1:
            spec["metric"] = None  # "heart disease deaths by race": everyone in scope died, so count them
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
        out.update(outcome="act", spec=spec, say=out["answer"], read=self.words(spec), typos=r.get("typos", []))
        return out

    def words(self, spec):
        """the spec in one line: what was understood, in the data's own names"""
        S = self.S
        m = spec.get("metric")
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

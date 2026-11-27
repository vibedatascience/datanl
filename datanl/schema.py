"""The dataset and its words: what each column is, what people call it, and what its values are called.

A column's role decides what a recipe may do with it:
  time      a date: the x of a trend
  measure   a number to average, sum or spread (delay, distance)
  rate      a 0/1 column: its mean is a share (late)
  ordinal   a small whole number with an order (month, hour): a group, or a trend's x
  category  a label (airline, airport): a group or a filter
"""
import os
import re

import pandas as pd


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


class Schema:
    def __init__(self, csv_path, words_path=None):
        self.path = csv_path
        self.df = pd.read_csv(csv_path)
        self.name = os.path.basename(csv_path)
        self.about = ""
        self.labels, self.units, self.order, self.value_names = {}, {}, {}, {}
        self.outcomes = []
        self.auto = set()  # phrases made from column names, not from a words file
        self.ignore, self.timeline, self.bins, self.caution, self.examples = [], None, {}, [], []  # columns that are the same result measured differently: never used to explain each other
        self.phrases = {}  # phrase (tuple of words) -> ("col", col) | ("val", col, value) | ("amb", [cols]) | ("rows",)
        self.rows_word = "rows"
        self.roles = {}
        self._infer()
        for c in self.df.columns:  # a column is always known by its own name
            self.phrases.setdefault(tuple(norm(c).split()), ("col", c))
            self.labels.setdefault(c, c.replace("_", " "))
        self.words_auto = not (words_path and os.path.exists(words_path))
        if not self.words_auto:
            self.words_text = open(words_path, encoding="utf-8").read()
        else:  # no words file: write one from the data (and, with an API key, one model call), then read it the same way
            from . import autowords
            self.words_text = autowords.ask_model(self, self.name, autowords.make(self, self.name))
        self._read_words(self.words_text.splitlines())
        # every value of a small category is known by its own name too ("JFK", "Delta Airlines"), words file or not
        for c, r in self.roles.items():
            if r == "category" and self.df[c].nunique() <= 500 and c not in self.ignore:
                for v in self.df[c].dropna().unique():
                    p = tuple(norm(v).split())
                    if p and p not in self.phrases:
                        self.phrases[p] = ("val", c, v)
                        self.auto.add(p)
        self._name_phrases()
        for c in self.ignore:  # design columns and ids: not offered, not matched
            self.roles[c] = "ignore"
        self.phrases = {k: v for k, v in self.phrases.items() if not (v[0] in ("col", "val") and v[1] in self.ignore)}
        for c, vals in self.order.items():
            self.df[c] = pd.Categorical(self.df[c], categories=vals, ordered=True)
        if self.words_auto and not self.examples:
            from . import autowords
            self.examples = autowords.tries(self)

    def _infer(self):
        for c in self.df.columns:
            s = self.df[c]
            if s.dtype == object or str(s.dtype).startswith("str"):
                ex = s.dropna().astype(str)
                if len(ex) and re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", ex.iloc[0]):
                    self.df[c] = pd.to_datetime(s)
                    self.roles[c] = "time"
                elif s.nunique() <= 500:
                    self.roles[c] = "category"
                elif ex.head(500).str.fullmatch(r"[A-Za-z]{0,3}[-_]?\d+|[0-9a-fA-F-]{16,}").mean() > 0.95:
                    self.roles[c] = "id"  # codes: Q23572, A-1001, uuids
                else:
                    self.roles[c] = "text"  # titles, names, URLs: counted and listed, never grouped
            elif pd.api.types.is_integer_dtype(s) and ((s.nunique() == len(s) and len(s) >= 50 and s.max() - s.min() < 3 * len(s)) or
                                                       re.search(r"(^|_)(id|no|num|code|cip\d*|zip|fips|seqn|key)$", c.lower())):
                self.roles[c] = "id"  # a row number, code or participant id: never averaged
            elif re.fullmatch(r"(lat|latitude|lon|lng|long|longitude)", c.lower()) and s.abs().max() <= 180:
                self.roles[c] = "coord"  # a map, not a number to average
            elif set(s.dropna().unique()) <= {0, 1}:
                self.roles[c] = "rate"
            elif pd.api.types.is_integer_dtype(s.dropna()) or (s.dropna() % 1 == 0).all() and s.nunique() <= 31:
                self.roles[c] = "ordinal" if s.nunique() <= 31 else "measure"
            else:
                self.roles[c] = "measure"

    def _read_words(self, lines):
        section = None
        for line in lines:
            line = line.rstrip()
            if line.startswith("## "):
                section = line[3:].strip().lower()
                continue
            if section is None and line and not line.startswith("#"):
                self.about += line + " "
            if not line.startswith("- "):
                continue
            body = line[2:]
            if section == "rows":
                words = [w.strip() for w in body.split(",")]
                self.rows_word = words[0]
                for w in words:
                    self.phrases[tuple(norm(w).split())] = ("rows",)
            elif section == "columns":
                col, rest = body.split(":", 1)
                parts = [p.strip() for p in rest.split("|")]
                for w in parts[0].split(","):
                    self.phrases[tuple(norm(w).split())] = ("col", col.strip())
                for p in parts[1:]:
                    k, _, v = p.partition(":")
                    if k.strip() == "unit":
                        self.units[col.strip()] = v.strip()
                    elif k.strip() == "label":
                        self.labels[col.strip()] = v.strip()
            elif section == "ambiguous":
                words, cols = body.split(":", 1)
                cols = [c.strip() for c in cols.split(",")]
                for w in words.split(","):
                    self.phrases[tuple(norm(w).split())] = ("amb", cols)
            elif section == "values":
                col, rest = body.split(":", 1)
                col = col.strip()
                for item in rest.split("|"):
                    value, _, names = item.partition("=")
                    value = value.strip()
                    if pd.api.types.is_numeric_dtype(self.df[col]):
                        value = type(self.df[col].dropna().iloc[0].item())(value)
                    first = names.split(",")[0].strip()
                    self.value_names.setdefault((col, value), first)
                    for w in names.split(","):
                        if w.strip():
                            self.phrases[tuple(norm(w).split())] = ("val", col, value)
            elif section == "try":
                self.examples.append(body.strip())
            elif section == "time":
                self.timeline = body.strip()
            elif section == "bins":
                col, rest = body.split(":", 1)
                self.bins[col.strip()] = [float(x) for x in rest.split(",")]
            elif section == "ignore":
                self.ignore += [c.strip() for c in body.split(",")]
            elif section == "caution":
                self.caution.append(body.strip())
            elif section == "outcomes":
                self.outcomes = [c.strip() for c in body.split(",")]
            elif section == "order":
                col, rest = body.split(":", 1)
                self.order[col.strip()] = [v.strip() for v in rest.split(",")]

    # ---- helpers the recipes use

    def _name_phrases(self):
        """with or without a words file, any part of a column's name finds it: "salary" finds median_starting_salary,
        and a word two columns share ("salary") asks which one"""
        stop = {"of", "the", "and", "in", "on", "a", "to", "for", "per", "by", "n", "no", "id", "is", "at", "x", "y", "pct", "num"}
        hits = {}
        for c in self.df.columns:
            if self.roles.get(c) in ("ignore",):
                continue
            toks = norm(c).split()
            for i in range(len(toks)):
                for j in range(i + 1, min(i + 3, len(toks)) + 1):
                    p = toks[i:j]
                    if all(t in stop or t.isdigit() or len(t) < 3 for t in p):
                        continue
                    for q in {tuple(p), tuple(p[:-1] + [p[-1] + "s"]), tuple(p[:-1] + [p[-1][:-1]]) if p[-1].endswith("s") else tuple(p)}:
                        hits.setdefault(q, set()).add(c)
        for p, cols in hits.items():
            if p in self.phrases:
                continue
            self.auto.add(p)
            cols = sorted(cols, key=list(self.df.columns).index)
            self.phrases[p] = ("col", cols[0]) if len(cols) == 1 else ("amb", cols)

    def virtual(self, c):
        """a number used as a group ("death rate by age") becomes an ordered column of ranges"""
        name = c + " group"
        self.roles[name] = "ordinal"
        self.labels[name] = self.label(c) + " group"
        return name

    def label(self, c):
        return self.labels.get(c, c)

    def unit(self, c):
        return self.units.get(c, "")

    def cols(self, *roles):
        return [c for c, r in self.roles.items() if r in roles]

    def describe(self):
        rows = []
        for c in self.df.columns:
            s = self.df[c]
            ex = s.dropna()
            rows.append({
                "column": c, "means": self.label(c), "role": self.roles[c],
                "missing": "%.1f%%" % (100 * s.isna().mean()),
                "unique": s.nunique(),
                "example": ", ".join(str(v)[:16] for v in ex.drop_duplicates().head(3)),
            })
        return pd.DataFrame(rows)

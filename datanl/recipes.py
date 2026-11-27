"""The vetted analyses. Each recipe is a code template: the agent fills in column names and values (checked
against the data, written with repr), the code runs, and the same code is shown under the answer.
A recipe never sees the question; it only gets the spec. The statistics are chosen here, once:
  means come with a 95% confidence interval and n; groups under 30 rows are left out and said so;
  two groups: Welch t-test and Mann-Whitney; more: Kruskal-Wallis; shares: z-test or chi-square;
  models: a held-out 20%, a baseline to beat, and the full report."""
import textwrap

import numpy as np
import pandas as pd
from scipy import stats

from . import chart

MIN_N_MAX = 30
MAX_GROUPS = 20


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def pv(p):
    """a p-value in words a person can read: '= 0.023', '< 0.001'"""
    return "< 0.001" if p < 0.001 else "= %.3f" % p


def blk(s):
    return textwrap.dedent(s).strip("\n") + "\n"


def py(v):
    return v.item() if hasattr(v, "item") else v


def where(filters):
    parts = []
    for c, op, v in filters:
        if op == "in":
            parts.append("df[%r].isin(%r)" % (c, [py(x) for x in v]))
        else:
            parts.append("(df[%r] %s %r)" % (c, op, py(v)))
    return "d = df[" + " & ".join(parts) + "]" if parts else "d = df"


def binned(x, edges=None, k=8):
    """a number as ordered ranges: the words file's cut points, or k equal-count ranges"""
    x = pd.Series(x, dtype=float)
    if edges is None:
        q = np.nanpercentile(x, np.linspace(0, 100, k + 1))[1:-1]
        edges = sorted({float("%.2g" % v) for v in q})
    edges = list(edges)
    f = lambda v: ("%g" % v)
    labels = ["under " + f(edges[0])] + ["%s-%s" % (f(a), f(b)) for a, b in zip(edges, edges[1:])] + [f(edges[-1]) + "+"]
    return pd.cut(x, [-np.inf] + edges + [np.inf], right=False, labels=labels)


def run(code, S, path, **extra):
    ns = {"df": S.df, "pd": pd, "np": np, "stats": stats, "chart": chart, "ci": ci, "pv": pv, "binned": binned, "S": S, "path": path}
    ns.update(extra)
    code = textwrap.dedent(code).strip()
    exec(compile(code, "<recipe>", "exec"), ns)
    return ns, code


class Recipes:
    def __init__(self, S):
        self.S = S
        self.bins = {}  # virtual group column -> (number column, cut points), set for each spec

    def min_n(self):
        """the smallest group a recipe reports: 30 rows on a big table, 1% of rows on a small one, never under 5"""
        return int(min(MIN_N_MAX, max(5, round(0.01 * len(self.S.df)))))

    def where(self, filters):
        code = where(filters)
        for v, (c, edges) in self.bins.items():
            code += "; d = d.assign(**{%r: binned(d[%r], %r)})" % (v, c, edges)
        return code

    # ---- words

    def vname(self, c, v):
        n = self.S.value_names.get((c, v))
        if n and not isinstance(v, str):
            return n.title()
        if not isinstance(v, str) and self.S.roles.get(c) == "ordinal":
            return "%s %s" % (self.S.label(c), v)
        return str(v)

    def scope(self, filters):
        if not filters:
            return "all %s" % self.S.rows_word
        out, f = [], list(filters)
        for c in {x[0] for x in f}:  # "age >= 50 and age < 60" reads "age 50-60"
            lo = [x for x in f if x[0] == c and x[1] in (">", ">=")]
            hi = [x for x in f if x[0] == c and x[1] in ("<", "<=")]
            if lo and hi:
                out.append("%s %s-%s" % (self.S.label(c), chart.fmt(lo[0][2]), chart.fmt(hi[0][2], self.S.unit(c))))
                f = [x for x in f if x not in (lo[0], hi[0])]
        for c, op, v in f:
            if op == "==":
                out.append(self.vname(c, v))
            elif op == "!=":
                out.append("not " + self.vname(c, v))
            elif op == "in":
                out.append(" or ".join(self.vname(c, x) for x in v))
            else:
                out.append("%s %s %s" % (self.S.label(c), {">": "over", ">=": "at least", "<": "under", "<=": "at most"}[op],
                                         chart.fmt(v, self.S.unit(c))))
        return ", ".join(out)

    def agg_word(self, agg, c):
        if self.S.roles.get(c) == "rate":
            return "share"
        return {"mean": "average", "median": "median", "sum": "total", "max": "maximum", "min": "minimum", "std": "standard deviation",
                "var": "variance"}.get(agg, agg)

    def val(self, c, v):
        """a value in its unit; a rate's mean is shown as a percent"""
        return chart.fmt(v * 100 if self.S.roles.get(c) == "rate" else v, self.S.unit(c))

    def scale(self, c):
        return 100 if self.S.roles.get(c) == "rate" else 1

    # ---- recipes

    def describe(self, sp, path):
        S = self.S
        ns, code = run("table = S.describe()", S, path)
        n = len(S.df)
        return {"title": "What is in %s" % S.name, "table": ns["table"], "chart": None, "code": code,
                "answer": "%s rows and %d columns. %s" % (f"{n:,}", S.df.shape[1], S.about.strip()),
                "method": [("rows", f"{n:,}"), ("columns", S.df.shape[1]),
                           ("what you can ask", "averages, breakdowns, trends, comparisons, distributions, relationships, drivers")]}

    def summary(self, sp, path):
        S, m, agg, f = self.S, sp["metric"], sp["agg"], sp["filters"]
        if m is None:  # how many
            code = blk(f"""
            {self.where(f)}
            value = len(d)
            share = value / len(df)
            """)
            tl = (S.cols("time") or [S.timeline])[0]
            if tl and S.roles.get(tl) == "time":
                code += blk(f"""
                per = d.groupby(d[{tl!r}].dt.to_period('M')).size()
                xs = [p.strftime('%b') for p in per.index]
                """)
            elif tl:
                code += blk(f"""
                per = d.groupby({tl!r}, observed=True).size()
                xs = [str(p) for p in per.index]
                """)
            if tl:
                code += blk(f"""
                path = chart.lines([('{S.rows_word}', xs, per.values)], path,
                                   title={("How many %s: %s" % (S.rows_word, self.scope(f)))!r},
                                   subtitle={("%s per %s" % (S.rows_word.capitalize(), "month" if S.roles.get(tl) == "time" else S.label(tl)))!r})
                table = per.rename('{S.rows_word}').to_frame()
                table.index = table.index.astype(str)
                table = table.reset_index()
                """)
            else:
                code += "path = None\ntable = None\n"
            ns, code = run(code, S, path)
            return {"title": "How many %s: %s" % (S.rows_word, self.scope(f)), "chart": ns["path"], "code": code,
                    "table": ns["table"],
                    "answer": "%s %s (%.1f%% of all %s %s)." % (f"{ns['value']:,}", S.rows_word, 100 * ns["share"], f"{len(S.df):,}", S.rows_word),
                    "method": [("count", "rows that match the filters"), ("filters", self.scope(f))]}
        k = self.scale(m)
        code = blk(f"""
        {self.where(f)}
        x = d[{m!r}].dropna()
        value = x.{agg}()
        lo, hi = ci(x) if {agg!r} == 'mean' else (np.nan, np.nan)
        base = df[{m!r}].dropna().{agg}()
        path = chart.hist(x.values * {k}, path, title={("%s %s: %s" % (self.agg_word(agg, m).capitalize(), S.label(m), self.scope(f)))!r},
                          subtitle={("Each bar counts %s; the red line is this group, the dashed line all %s" % (S.rows_word, S.rows_word))!r},
                          unit={S.unit(m)!r}, marks=[('this', value * {k}), ('all {S.rows_word}', base * {k})])
        """)
        ns, code = run(code, S, path)
        v, b = ns["value"], ns["base"]
        civ = "" if np.isnan(ns["lo"]) else " (95%% CI %s to %s)" % (self.val(m, ns["lo"]), self.val(m, ns["hi"]))
        ans = "%s %s for %s: %s%s, from %s %s. All %s: %s." % (
            self.agg_word(agg, m).capitalize(), S.label(m), self.scope(f), self.val(m, v), civ, f"{len(ns['x']):,}",
            S.rows_word, S.rows_word, self.val(m, b))
        table = pd.DataFrame({"": ["this group", "all " + S.rows_word], "n": [len(ns["x"]), int(S.df[m].notna().sum())],
                              self.agg_word(agg, m): [self.val(m, v), self.val(m, b)]})
        return {"title": ans.split(":")[0], "answer": ans, "chart": ns["path"], "code": code, "table": table,
                "method": [("n", f"{len(ns['x']):,}"), ("missing dropped", f"{int(ns['d'][m].isna().sum()):,}"),
                           ("interval", "t-based 95% CI on the mean" if agg == "mean" else "none for this statistic")]}

    def breakdown(self, sp, path):
        S, m, agg, g, f = self.S, sp["metric"], sp["agg"], sp["group"], sp["filters"]
        ordinal = S.roles[g] == "ordinal" or g in S.order
        if m is None:
            code = blk(f"""
            {self.where(f)}
            t = d.groupby({g!r}, observed=True).size().rename('n').to_frame()
            t['share'] = t['n'] / t['n'].sum() * 100
            t = t if {ordinal} else t.sort_values('n', ascending=False)
            shown = t.head({MAX_GROUPS})
            path = chart.bars([str(i) for i in shown.index], shown['n'].values, path, horizontal={not ordinal},
                              title={("%s by %s: %s" % (S.rows_word.capitalize(), S.label(g), self.scope(f)))!r},
                              subtitle={("Number of %s in each %s" % (S.rows_word, S.label(g)))!r})
            """)
            ns, code = run(code, S, path)
            t = ns["t"]
            top = t["n"].idxmax()
            ans = "Most %s: %s, %s (%.1f%%). Fewest: %s, %s." % (S.rows_word, top, f"{t['n'].max():,}", t.loc[top, "share"],
                                                                t["n"].idxmin(), f"{t['n'].min():,}")
            tab = t.reset_index().rename(columns={"share": "share %"})
            tab["share %"] = tab["share %"].round(1)
            return {"title": "%s by %s" % (S.rows_word.capitalize(), S.label(g)), "answer": ans, "chart": ns["path"],
                    "code": code, "table": tab, "method": [("groups", len(t)), ("filters", self.scope(f))]}
        k = self.scale(m)
        code = blk(f"""
        {self.where(f)}
        t = d.groupby({g!r}, observed=True)[{m!r}].agg(['{agg}', 'count', 'std'])
        t.columns = ['value', 'n', 'sd']
        small = t[t['n'] < {self.min_n()}]
        t = t[t['n'] >= {self.min_n()}]
        t['lo'] = t['value'] - 1.96 * t['sd'] / np.sqrt(t['n'])
        t['hi'] = t['value'] + 1.96 * t['sd'] / np.sqrt(t['n'])
        t = t if {ordinal} else t.sort_values('value', ascending=False).head({MAX_GROUPS})
        overall = d[{m!r}].{agg}()
        path = chart.bars([str(i) for i in t.index], t['value'].values * {k}, path, horizontal={not ordinal},
                          lo=t['lo'].values * {k} if {agg!r} == 'mean' else None, hi=t['hi'].values * {k} if {agg!r} == 'mean' else None,
                          n=t['n'].values, ref=overall * {k}, unit={S.unit(m)!r},
                          title={("%s %s by %s: %s" % (self.agg_word(agg, m).capitalize(), S.label(m), S.label(g), self.scope(f)))!r},
                          subtitle={("Red: the highest. Lines: 95%% confidence interval. Dashed: all %s in scope." % S.rows_word if agg == "mean" else "Red: the highest. Dashed: all %s in scope." % S.rows_word)!r})
        """)
        ns, code = run(code, S, path)
        t = ns["t"]
        hi_i, lo_i = t["value"].idxmax(), t["value"].idxmin()
        ans = "Highest: %s, %s (n=%s). Lowest: %s, %s. Across %s: %s." % (
            self.vname(g, hi_i), self.val(m, t.loc[hi_i, "value"]), f"{int(t.loc[hi_i, 'n']):,}", self.vname(g, lo_i), self.val(m, t.loc[lo_i, "value"]),
            self.scope(f), self.val(m, ns["overall"]))
        if len(ns["small"]):
            ans += " Left out for having under %d %s: %s." % (self.min_n(), S.rows_word, ", ".join(self.vname(g, i) for i in ns["small"].index))
        tab = t.reset_index()
        for c in ("value", "lo", "hi", "sd"):
            tab[c] = (tab[c] * k).round(2)
        tab = tab.rename(columns={"value": self.agg_word(agg, m), "lo": "ci low", "hi": "ci high"})
        return {"title": "%s %s by %s" % (self.agg_word(agg, m).capitalize(), S.label(m), S.label(g)), "answer": ans,
                "chart": ns["path"], "code": code, "table": tab,
                "method": [("statistic", self.agg_word(agg, m)), ("interval", "mean +/- 1.96 SE" if agg == "mean" else "none"),
                           ("groups shown", len(t)), ("smallest group kept", "%d rows" % self.min_n()), ("filters", self.scope(f))]}

    def top(self, sp, path):
        S, m, agg, g, f, n, order = self.S, sp["metric"], sp["agg"], sp["group"], sp["filters"], sp.get("n") or 10, sp.get("order", "desc")
        asc = order == "asc"
        if m is None:
            code = blk(f"""
            {self.where(f)}
            t = d[{g!r}].value_counts().sort_values(ascending={asc}).head({n})
            path = chart.lollipop([str(i) for i in t.index], t.values, path,
                                  title={("%s %d %s by number of %s: %s" % ("Bottom" if asc else "Top", n, S.label(g) + "s", S.rows_word, self.scope(f)))!r},
                                  subtitle={("Number of %s; red is number one" % S.rows_word)!r})
            share = t.sum() / len(d)
            """)
            ns, code = run(code, S, path)
            t = ns["t"]
            ans = "%s: %s with %s %s. These %d hold %.0f%% of %s." % ("Fewest" if asc else "Most", t.index[0], f"{t.iloc[0]:,}",
                                                                       S.rows_word, len(t), 100 * ns["share"], self.scope(f))
            tab = t.rename_axis(g).reset_index(name=S.rows_word)
            return {"title": "Top %s by %s" % (S.label(g) + "s", S.rows_word), "answer": ans, "chart": ns["path"],
                    "code": code, "table": tab, "method": [("ranked by", "count"), ("filters", self.scope(f))]}
        k = self.scale(m)
        code = blk(f"""
        {self.where(f)}
        t = d.groupby({g!r}, observed=True)[{m!r}].agg(['{agg}', 'count'])
        t.columns = ['value', 'n']
        t = t[t['n'] >= {self.min_n()}].sort_values('value', ascending={asc}).head({n})
        path = chart.lollipop([str(i) for i in t.index], t['value'].values * {k}, path, unit={S.unit(m)!r}, n=t['n'].values,
                              title={("%s %d %s by %s %s" % ("Bottom" if asc else "Top", n, S.label(g) + "s", self.agg_word(agg, m), S.label(m)))!r},
                              subtitle={("%s with at least %d %s; n in brackets" % (self.scope(f).capitalize(), self.min_n(), S.rows_word))!r})
        """)
        ns, code = run(code, S, path)
        t = ns["t"]
        ans = "%s: %s, %s %s (n=%s)." % ("Lowest" if asc else "Highest", t.index[0], self.agg_word(agg, m),
                                          self.val(m, t["value"].iloc[0]), f"{int(t['n'].iloc[0]):,}")
        tab = t.reset_index()
        tab["value"] = (tab["value"] * k).round(2)
        return {"title": "Top %s by %s" % (S.label(g) + "s", S.label(m)), "answer": ans, "chart": ns["path"], "code": code,
                "table": tab.rename(columns={"value": self.agg_word(agg, m)}),
                "method": [("ranked by", "%s %s" % (self.agg_word(agg, m), S.label(m))), ("smallest group kept", self.min_n())]}

    def trend(self, sp, path):
        S, m, agg, f, split = self.S, sp["metric"], sp["agg"], sp["filters"], sp.get("split")
        xcol = sp.get("x") or (S.cols("time") or [S.timeline])[0]
        if xcol is None:
            return self.none("Trend", "%s has no date or year column to follow over time. Ask for a breakdown instead." % S.name)
        timecol = S.roles[xcol] == "time"
        grain = sp.get("grain") or "MS"
        val = ".size()" if m is None else "[%r].%s()" % (m, agg)
        k = 1 if m is None else self.scale(m)
        key = "pd.Grouper(key=%r, freq=%r)" % (xcol, grain) if timecol else repr(xcol)
        if split:
            code = blk(f"""
            {self.where(f)}
            keep = d[{split!r}].value_counts().head(5).index
            d = d[d[{split!r}].isin(keep)]
            t = d.groupby([{key}, {split!r}], observed=True){val}.unstack({split!r})
            t = t[keep]
            """)
        else:
            code = blk(f"""
            {self.where(f)}
            t = d.groupby({key}, observed=True){val}.to_frame('value')
            """)
        tick = ("[p.strftime('%b') for p in t.index]" if grain == "MS" else "list(t.index)") if timecol else \
            "[int(v) if isinstance(v, float) and v == int(v) else v for v in t.index]"
        what = S.rows_word if m is None else "%s %s" % (self.agg_word(agg, m), S.label(m))
        per = {"MS": "month", "W": "week", "D": "day"}[grain] if timecol else S.label(xcol)
        code += blk(f"""
        xs = {tick}
        series = [(str(c), xs, t[c].values * {k}) for c in t.columns]
        path = chart.lines(series, path, unit={'' if m is None else S.unit(m)!r}, xlabel={'' if timecol else S.label(xcol)!r},
                           title={("%s by %s: %s" % (what.capitalize(), per, self.scope(f)))!r},
                           subtitle={("Each point is one %s%s" % (per, "; the 5 largest %ss" % S.label(split) if split else ""))!r},
                           xticks=None if len(xs) <= 31 else (xs[::max(1, len(xs) // 12)],))
        """)
        ns, code = run(code, S, path)
        t = ns["t"]
        lab = ns["xs"]
        if split:
            last = t.iloc[-1] * k
            ans = "%s by %s for the 5 largest %ss. Highest in the last %s: %s, %s." % (
                what.capitalize(), per, S.label(split), per, last.idxmax(),
                chart.fmt(last.max(), "" if m is None else S.unit(m)))
        else:
            v = t["value"].values * k
            i, j = int(np.nanargmax(v)), int(np.nanargmin(v))
            u = "" if m is None else S.unit(m)
            ans = "Peak: %s, %s. Low: %s, %s. First %s %s, last %s %s." % (lab[i], chart.fmt(v[i], u), lab[j], chart.fmt(v[j], u),
                                                                       per, chart.fmt(v[0], u), per, chart.fmt(v[-1], u))
        tab = (t * k).round(2).reset_index()
        tab[tab.columns[0]] = lab
        return {"title": "%s by %s" % (what.capitalize(), per), "answer": ans, "chart": ns["path"], "code": code, "table": tab,
                "method": [("x", "%s, one point per %s" % (S.label(xcol), per)), ("value", what), ("filters", self.scope(f))]}

    def compare(self, sp, path):
        S, m, g, f, subset = self.S, sp["metric"], sp["group"], sp["filters"], sp.get("subset")
        rate = S.roles[m] == "rate"
        if subset and len(subset) == 1:
            code = blk(f"""
            {self.where(f)}
            d = d.assign(_g=np.where(d[{g!r}] == {py(subset[0])!r}, {str(subset[0])!r}, 'all others'))
            gcol = '_g'
            """)
        elif subset:
            code = blk(f"""
            {self.where(f + [(g, 'in', subset)])}
            gcol = {g!r}
            """)
        else:
            code = blk(f"""
            {self.where(f)}
            gcol = {g!r}
            keep = d[gcol].value_counts().head(8).index
            d = d[d[gcol].isin(keep)]
            """)
        code += blk(f"""
        groups = [(str(k), v[{m!r}].dropna().values) for k, v in d.groupby(gcol, observed=True)]
        groups = [x for x in groups if len(x[1]) >= {self.min_n()}]
        groups.sort(key=lambda x: (x[0] == 'all others', -np.mean(x[1])))
        """)
        if rate:
            code += blk(f"""
            counts = np.array([[v.sum(), len(v) - v.sum()] for _, v in groups])
            if len(groups) == 2:
                p1, p2 = counts[0, 0] / counts[0].sum(), counts[1, 0] / counts[1].sum()
                pool = counts[:, 0].sum() / counts.sum()
                z = (p1 - p2) / np.sqrt(pool * (1 - pool) * (1 / counts[0].sum() + 1 / counts[1].sum()))
                p = 2 * stats.norm.sf(abs(z))
                test = 'two-proportion z-test, z = %.2f, p %s' % (z, pv(p))
            else:
                chi2, p, dof, _ = stats.chi2_contingency(counts)
                test = 'chi-square test, chi2 = %.1f, df = %d, p %s' % (chi2, dof, pv(p))
            shares = [v.mean() * 100 for _, v in groups]
            n = [len(v) for _, v in groups]
            lo = [s - 196 * np.sqrt(s / 100 * (1 - s / 100) / k) for s, k in zip(shares, n)]
            hi = [s + 196 * np.sqrt(s / 100 * (1 - s / 100) / k) for s, k in zip(shares, n)]
            path = chart.bars([x[0] for x in groups], shares, path, lo=lo, hi=hi, n=n, unit='%',
                              title={("Share %s by %s: %s" % (S.label(m), S.label(g), self.scope(f)))!r},
                              subtitle='Red: the highest share. Lines: 95% confidence interval.')
            """)
        else:
            code += blk(f"""
            if len(groups) == 2:
                a, b = groups[0][1], groups[1][1]
                t_stat, p = stats.ttest_ind(a, b, equal_var=False)
                u_p = stats.mannwhitneyu(a, b).pvalue
                diff = a.mean() - b.mean()
                se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
                diff_lo, diff_hi = diff - 1.96 * se, diff + 1.96 * se
                d_eff = diff / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
                test = "Welch t-test p %s; Mann-Whitney p %s; Cohen's d = %.2f" % (pv(p), pv(u_p), d_eff)
            else:
                h, p = stats.kruskal(*[v for _, v in groups])
                allv = np.concatenate([v for _, v in groups])
                eps2 = (h - len(groups) + 1) / (len(allv) - len(groups))
                test = 'Kruskal-Wallis H = %.0f, p %s, effect (epsilon squared) = %.3f' % (h, pv(p), eps2)
            path = chart.ridges(groups, path, unit={S.unit(m)!r},
                                title={("%s by %s: %s" % (S.label(m).capitalize(), S.label(g), self.scope(f)))!r},
                                subtitle='Each shape is how the values spread in one group; the line is its median. Sorted by mean.')
            """)
        ns, code = run(code, S, path)
        groups = ns["groups"]
        tab = pd.DataFrame({S.label(g): [x[0] for x in groups], "n": [len(x[1]) for x in groups],
                            "mean": [self.val(m, np.mean(x[1])) for x in groups],
                            "median": [self.val(m, np.median(x[1])) for x in groups] if not rate else ["" for _ in groups]})
        big = sum(len(x[1]) for x in groups) > 20000
        caveat = " With this many %s even small gaps pass a test; the size of the gap is what matters." % S.rows_word if big else ""
        if rate and len(groups) == 2:
            gap = ns["shares"][0] - ns["shares"][1]
            ans = "%s: %s %s vs %s for %s, %.1f points %s (p %s).%s" % (
                groups[0][0], chart.fmt(ns["shares"][0], "%"), S.label(m).split(" (")[0], chart.fmt(ns["shares"][1], "%"),
                groups[1][0], abs(gap), "higher" if gap > 0 else "lower", pv(ns["p"]), caveat)
        elif rate:
            ans = "Highest share: %s, %s. Lowest: %s, %s. %s.%s" % (groups[0][0], chart.fmt(ns["shares"][0], "%"),
                                                                 groups[-1][0], chart.fmt(ns["shares"][-1], "%"), ns["test"], caveat)
        elif len(groups) == 2:
            u = S.unit(m)
            ans = "%s averages %s %s %s than %s (95%% CI of the gap %s to %s). Medians: %s vs %s. %s.%s" % (
                groups[0][0], chart.fmt(abs(ns["diff"]), u), "more" if ns["diff"] > 0 else "less", S.label(m), groups[1][0],
                chart.fmt(ns["diff_lo"], u), chart.fmt(ns["diff_hi"], u), self.val(m, np.median(groups[0][1])),
                self.val(m, np.median(groups[1][1])), ns["test"], caveat)
        else:
            ans = "Highest mean: %s, %s. Lowest: %s, %s. %s.%s" % (groups[0][0], self.val(m, np.mean(groups[0][1])),
                                                                 groups[-1][0], self.val(m, np.mean(groups[-1][1])), ns["test"], caveat)
        return {"title": "%s by %s" % (S.label(m).capitalize(), S.label(g)), "answer": ans, "chart": ns["path"], "code": code,
                "table": tab, "method": [("test", ns["test"]), ("groups", len(groups)), ("filters", self.scope(f)),
                                         ("why this test", "shares: z / chi-square; numbers: Welch t for the mean and "
                                          "Mann-Whitney for skewed data (2 groups), Kruskal-Wallis (3+)")]}

    def distribution(self, sp, path):
        S, m, f = self.S, sp["metric"], sp["filters"]
        k = self.scale(m)
        code = blk(f"""
        {self.where(f)}
        x = d[{m!r}].dropna()
        q = x.quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
        table = pd.DataFrame({{'statistic': ['n', 'mean', 'sd', 'min', 'p10', 'p25', 'median', 'p75', 'p90', 'p99', 'max', 'skew'],
                              'value': [len(x), x.mean(), x.std(), x.min(), *q.values, x.max(), x.skew()]}})
        path = chart.hist(x.values * {k}, path, unit={S.unit(m)!r}, marks=[('median', q[0.5] * {k}), ('mean', x.mean() * {k})],
                          title={("Distribution of %s: %s" % (S.label(m), self.scope(f)))!r},
                          subtitle={("How many %s fall at each value" % S.rows_word)!r})
        """)
        ns, code = run(code, S, path)
        x, q = ns["x"], ns["q"]
        sk = x.skew()
        shape = "right-skewed: a long tail of high values" if sk > 1 else "left-skewed" if sk < -1 else "fairly symmetric"
        ans = "Median %s, middle half from %s to %s, 90%% under %s. The shape is %s (skew %.1f), so the mean (%s) %s." % (
            self.val(m, q[0.5]), self.val(m, q[0.25]), self.val(m, q[0.75]), self.val(m, q[0.9]), shape, sk,
            self.val(m, x.mean()), "is pulled up by the tail; the median is the typical value" if sk > 1 else "and median agree")
        t = ns["table"].copy()
        t["value"] = [f"{len(x):,}"] + [self.val(m, v) for v in t["value"].iloc[1:-1]] + ["%.2f" % sk]
        return {"title": "Distribution of %s" % S.label(m), "answer": ans, "chart": ns["path"], "code": code, "table": t,
                "method": [("n", f"{len(x):,}"), ("chart", "0.5th-99.5th percentile shown; stats use every value")]}

    def relationship(self, sp, path):
        S, xcol, ycol, f = self.S, sp["x"], sp["metric"], sp["filters"]
        code = blk(f"""
        {self.where(f)}
        p = d[[{xcol!r}, {ycol!r}]].dropna()
        x, y = p[{xcol!r}].values.astype(float), p[{ycol!r}].values.astype(float)
        r, r_p = stats.pearsonr(x, y)
        rho = stats.spearmanr(x, y).statistic
        fit = stats.linregress(x, y)
        z = np.arctanh(r); se = 1 / np.sqrt(len(x) - 3)
        r_lo, r_hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
        path = chart.relation(x, y, path, xunit={S.unit(xcol)!r}, yunit={S.unit(ycol)!r}, xlabel={S.label(xcol)!r},
                              ylabel={S.label(ycol)!r}, fit=(fit.intercept, fit.slope),
                              title={("%s vs %s: %s" % (S.label(ycol).capitalize(), S.label(xcol), self.scope(f)))!r},
                              subtitle='Shading: how many rows sit there (log scale). Red: the average of y in each 5% slice of x.')
        """)
        ns, code = run(code, S, path)
        r, rho = ns["r"], ns["rho"]
        strength = "very strong" if abs(r) >= 0.8 else "strong" if abs(r) >= 0.5 else "moderate" if abs(r) >= 0.3 else "weak" if abs(r) >= 0.1 else "almost no"
        step = 10 ** np.floor(np.log10(max(np.std(ns["x"]), 1e-9)))
        ans = "%s link (r = %.2f, 95%% CI %.2f to %.2f; rank rho = %.2f). On a straight line, each %s more %s goes with %s %s %s. This is association, not cause." % (
            strength.capitalize(), r, ns["r_lo"], ns["r_hi"], rho, chart.fmt(step, S.unit(xcol)), S.label(xcol),
            chart.fmt(abs(ns["fit"].slope * step), S.unit(ycol)), "more" if ns["fit"].slope > 0 else "less", S.label(ycol))
        tab = pd.DataFrame({"statistic": ["n", "pearson r", "spearman rho", "slope", "intercept", "r squared"],
                            "value": [f"{len(ns['x']):,}", "%.3f" % r, "%.3f" % rho, "%.4f" % ns["fit"].slope,
                                      "%.2f" % ns["fit"].intercept, "%.3f" % r ** 2]})
        return {"title": "%s vs %s" % (S.label(ycol).capitalize(), S.label(xcol)), "answer": ans, "chart": ns["path"],
                "code": code, "table": tab,
                "method": [("n", f"{len(ns['x']):,}"), ("tests", "Pearson (straight line) and Spearman (any steady rise)"),
                           ("chart", "0.5th-99.5th percentile of each axis shown")]}

    def heatmap(self, sp, path):
        S, m, agg, f = self.S, sp["metric"], sp["agg"], sp["filters"]
        rows, cols = sp["group"], sp["group2"]
        k = 1 if m is None else self.scale(m)
        val = ".size()" if m is None else "[%r].%s()" % (m, agg)
        what = S.rows_word if m is None else "%s %s" % (self.agg_word(agg, m), S.label(m))
        code = blk(f"""
        {self.where(f)}
        g = d.groupby([{rows!r}, {cols!r}], observed=True)
        t = g{val}.unstack({cols!r}) * {k}
        n = g.size().unstack({cols!r})
        t = t.where(n >= {self.min_n()}).dropna(how='all').dropna(axis=1, how='all')
        shown = t.copy()
        shown.index = [short({rows!r}, v) for v in t.index]
        shown.columns = [short({cols!r}, v) for v in t.columns]
        path = chart.heat(shown, path, unit={'' if m is None else S.unit(m)!r}, xlabel={S.label(cols)!r}, ylabel={S.label(rows)!r},
                          title={("%s by %s and %s: %s" % (what.capitalize(), S.label(rows), S.label(cols), self.scope(f)))!r},
                          subtitle='Each cell is one combination; blank cells have under {self.min_n()} rows.')
        """)
        ns, code = run(code, S, path, short=self.short)
        t = ns["t"]
        st = t.stack()
        (r1, c1), (r2, c2) = st.idxmax(), st.idxmin()
        u = "" if m is None else S.unit(m)
        ans = "Highest: %s, %s (%s). Lowest: %s, %s (%s)." % (
            self.vname(rows, r1), self.vname(cols, c1), chart.fmt(st.max(), u), self.vname(rows, r2), self.vname(cols, c2),
            chart.fmt(st.min(), u))
        return {"title": "%s by %s and %s" % (what.capitalize(), S.label(rows), S.label(cols)), "answer": ans,
                "chart": ns["path"], "code": code, "table": t.round(1).reset_index(),
                "method": [("cells", int(t.notna().sum().sum())), ("smallest cell kept", self.min_n()), ("filters", self.scope(f))]}

    def model(self, sp, path):
        S, y, X, f = self.S, sp["metric"], sp["X"], sp["filters"]
        binary = S.roles[y] == "rate"
        cats = [c for c in X if S.roles[c] == "category" or (S.roles[c] == "ordinal" and S.df[c].nunique() <= 12) or c in S.order]
        nums = [c for c in X if c not in cats]
        code = blk(f"""
        from sklearn.model_selection import train_test_split
        from sklearn import metrics
        import statsmodels.api as sm
        {self.where(f)}
        p = d[[{y!r}] + {X!r}].dropna()
        dropped = len(d) - len(p)
        sampled = len(p) > 50000
        p = p.sample(50000, random_state=0) if sampled else p  # at most 50,000 rows: the fit stays quick on a small server
        Xd = pd.get_dummies(p[{cats!r}].astype(str), drop_first=False, dtype=float)
        ref = {{c: p[c].astype(str).mode()[0] for c in {cats!r}}}  # the most common level is the baseline
        Xd = Xd.drop(columns=['%s_%s' % (c, v) for c, v in ref.items()])
        Z = (p[{nums!r}] - p[{nums!r}].mean()) / p[{nums!r}].std()  # numbers standardized: effect per 1 SD
        Xm = sm.add_constant(pd.concat([Z, Xd], axis=1))
        M = Xm.values.astype(float)
        G = M.T @ M  # one small matrix: a column adds nothing new when the columns' cross-products say so
        keep = []
        for j, col in enumerate(Xm.columns):  # non_hdl = total - hdl is dropped here
            idx = [Xm.columns.get_loc(k) for k in keep] + [j]
            if np.linalg.matrix_rank(G[np.ix_(idx, idx)], tol=1e-8 * np.trace(G)) > len(keep):
                keep.append(col)
        collinear = [c for c in Xm.columns if c not in keep]
        Xm = Xm[keep]
        tr, te = train_test_split(np.arange(len(p)), test_size=0.2, random_state=0)
        yv = p[{y!r}].values
        """)
        if binary:
            code += blk("""
            fit = sm.Logit(yv[tr], Xm.iloc[tr]).fit(disp=0, maxiter=200)
            prob = fit.predict(Xm.iloc[te])
            pred = (prob >= 0.5).astype(int)
            auc = metrics.roc_auc_score(yv[te], prob)
            acc = metrics.accuracy_score(yv[te], pred)
            prec = metrics.precision_score(yv[te], pred, zero_division=0)
            rec = metrics.recall_score(yv[te], pred)
            base_acc = max(yv[te].mean(), 1 - yv[te].mean())
            loss = metrics.log_loss(yv[te], prob)
            est, ci_ = np.exp(fit.params), np.exp(fit.conf_int())
            """)
        else:
            code += blk("""
            fit = sm.OLS(yv[tr], Xm.iloc[tr]).fit(cov_type='HC3')
            pred = fit.predict(Xm.iloc[te])
            r2 = metrics.r2_score(yv[te], pred)
            rmse = metrics.root_mean_squared_error(yv[te], pred)
            mae = metrics.mean_absolute_error(yv[te], pred)
            base_rmse = metrics.root_mean_squared_error(yv[te], np.full(len(te), yv[tr].mean()))
            est, ci_ = fit.params, fit.conf_int()
            """)
        code += blk(f"""
        c = pd.DataFrame({{'est': est, 'lo': ci_[0], 'hi': ci_[1], 'p': fit.pvalues}}).drop('const')
        c['size'] = np.abs(np.log(c['est'])) if {binary} else np.abs(c['est'])
        top = c.sort_values('size', ascending=False).head(15)
        """)
        what = "more " + S.label(y).split(" (")[0] if not binary else "higher odds of " + S.label(y).split(" (")[0]
        if binary:
            xl = "odds ratio (x1 = no effect; per 1 SD for numbers, vs the most common level for labels)"
        else:
            xl = "change in %s (%s) per 1 SD for numbers, vs the most common level for labels" % (S.label(y), S.unit(y))
        code += blk(f"""
        names = [term(t, {nums!r}, ref) for t in top.index]
        path = chart.coefs(names, top['est'].values, top['lo'].values, top['hi'].values, path, xlabel={xl!r}, log={binary},
                           title={("What goes with %s: %s" % (S.label(y), self.scope(f)))!r},
                           subtitle={("The 15 largest effects with 95%% confidence intervals. Red: %s; navy: the opposite." % what)!r})
        """)
        ns, code = run(code, S, path, term=self.term)
        top, c = ns["top"], ns["c"]
        n_all, n_used = len(ns["d"]), len(ns["p"])
        n_tr, n_te = len(ns["tr"]), len(ns["te"])
        yv = ns["yv"]
        lead = ns["names"][0]
        if binary:
            verdict = "good" if ns["auc"] >= 0.8 else "fair" if ns["auc"] >= 0.7 else "weak"
            score = ("AUC %.3f; at a 0.5 cut-off accuracy %.1f%% (always guessing the common class: %.1f%%), "
                     "precision %.1f%%, recall %.1f%%" % (ns["auc"], 100 * ns["acc"], 100 * ns["base_acc"], 100 * ns["prec"], 100 * ns["rec"]))
            short = S.label(y).split(" (")[0]
            ans = ("The model is %s at telling \u201c%s\u201d from the rest (AUC %.2f). Strongest link: %s (odds x%.2f). "
                   "At a 0.5 cut-off it finds %.0f%% of the \u201c%s\u201d %s (recall); %.0f%% of all %s are."
                   % (verdict, short, ns["auc"], lead, top["est"].iloc[0], 100 * ns["rec"], short, S.rows_word, 100 * yv.mean(), S.rows_word))
            ytxt = "%s: binary (1 = yes), %.1f%% are 1" % (S.label(y), 100 * yv.mean())
            loss = "log loss (logistic regression); held-out log loss %.3f" % ns["loss"]
        else:
            verdict = "good" if ns["r2"] >= 0.5 else "fair" if ns["r2"] >= 0.2 else "weak"
            score = "R squared %.3f; RMSE %.1f vs %.1f for always guessing the mean; MAE %.1f" % (
                ns["r2"], ns["rmse"], ns["base_rmse"], ns["mae"])
            ans = ("The model is %s: these columns explain %.0f%% of the variation in %s on held-out %s. "
                   "Strongest link: %s (%+.1f %s). Most of %s is not in this data."
                   % (verdict, 100 * ns["r2"], S.label(y), S.rows_word, lead, top["est"].iloc[0], S.unit(y), S.label(y)))
            q = np.percentile(yv, [1, 50, 99])
            ytxt = "%s: continuous (%s), median %.1f, 1st-99th percentile %.0f to %.0f, skew %.1f" % (
                S.label(y), S.unit(y), q[1], q[0], q[2], pd.Series(yv).skew())
            loss = "mean squared error (ordinary least squares, robust HC3 errors)"
        report = pd.DataFrame({"item": ["Observations", "y (label)", "X (features)", "Preprocessing", "Resampling", "Training",
                                         "Testing", "Loss function", "Score", "Good or not"],
                               "what": ["%s rows in scope, %s used%s" % (f"{n_all:,}", f"{n_used:,}", " (a random 50,000 of the complete rows)" if ns["sampled"] else ""), ytxt,
                                        ", ".join(S.label(x) for x in X) + " (%d terms after dummies)" % (len(ns["Xm"].columns) - 1),
                                        "numbers standardized (z); labels one-hot, the most common level as baseline; "
                                        "%s rows with a missing value dropped" % f"{ns['dropped']:,}" +
                                        ("; dropped as exact copies of other columns: %s" % ", ".join(ns["collinear"]) if ns["collinear"] else ""),
                                        "none" + (" (classes left as they are: %.0f%% / %.0f%%)" % (100 * yv.mean(), 100 - 100 * yv.mean()) if binary else ""),
                                        "%s rows (random 80%%)" % f"{n_tr:,}", "%s held-out rows (20%%), never seen in training" % f"{n_te:,}",
                                        loss, score, verdict]})
        coef = top.reset_index(drop=True)
        coef.insert(0, "term", ns["names"])
        coef = coef.drop(columns=["size"]).round(3)
        return {"title": "What goes with %s" % S.label(y), "answer": ans, "chart": ns["path"], "code": code,
                "table": report, "table2": coef,
                "method": [("model", "logistic regression" if binary else "linear regression"), ("held out", "20%"),
                           ("caution", "associations, not causes; columns not in the data cannot show up")]}

    def short(self, c, v):
        """a value as a tick label: "Jul" for month 7, "19" for hour 19"""
        n = self.S.value_names.get((c, v))
        return n.title()[:3] if n and not isinstance(v, str) else str(v)

    def term(self, t, nums, ref):
        S = self.S
        if t in nums:
            return S.label(t) + " (+1 SD)"
        col, _, lvl = t.partition("_") if t.split("_")[0] in S.df.columns else (None, None, None)
        for c in S.df.columns:
            if t.startswith(c + "_"):
                return "%s: %s (vs %s)" % (S.label(c), self.vname(c, self._cast(c, t[len(c) + 1:])), self.vname(c, self._cast(c, ref[c])))
        return t

    def _cast(self, c, v):
        if pd.api.types.is_numeric_dtype(self.S.df[c]) and not isinstance(self.S.df[c].dtype, pd.CategoricalDtype):
            try:
                return type(self.S.df[c].dropna().iloc[0].item())(float(v))
            except (ValueError, TypeError):
                return v
        return v

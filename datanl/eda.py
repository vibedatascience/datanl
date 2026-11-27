"""Generic EDA recipes: what Kaggle EDA notebooks and ydata-profiling do on any table, with no words file.

Dataset:  profile (overview + alerts), columns (info), shape, missing, duplicates, head / tail / sample, stats
          (describe), corr (matrix), outliers, uniques, constant, memory, cluster
Column:   counts (value counts, bar, pie), quantiles, normality (skew, Q-Q), box, rows (sort, top rows, filter),
          correlates (everything ranked against one column)
Pairs:    crosstab (two labels: counts, row shares, chi-square, Cramer's V)
Each is a code template, run and shown like the other recipes."""
import re

import numpy as np
import pandas as pd

from . import chart
from .recipes import blk, run, py


class EDA:
    # ---- the columns a recipe may use, in the order they appear

    def num_cols(self, max_missing=1.0):
        S = self.S
        return [c for c in S.df.columns if S.roles.get(c) in ("measure", "rate", "ordinal")
                and pd.api.types.is_numeric_dtype(S.df[c]) and S.df[c].isna().mean() <= max_missing]

    def cat_cols(self, max_levels=50):
        S = self.S
        return [c for c in S.df.columns if S.roles.get(c) in ("category", "ordinal") and 1 < S.df[c].nunique() <= max_levels]

    def none(self, title, say):
        return {"title": title, "answer": say, "chart": None, "code": "", "table": None, "method": [], "nothing": True}

    def shown_cols(self):
        return [c for c in self.S.df.columns if self.S.roles.get(c) != "ignore"]

    # ---- dataset

    def profile(self, sp, path):
        S = self.S
        code = blk(f"""
        cols = {self.shown_cols()!r}
        d = df[cols]
        prof = pd.DataFrame({{'column': cols,
                             'type': [S.roles[c] for c in cols],
                             'missing %': [round(100 * d[c].isna().mean(), 1) for c in cols],
                             'unique': [d[c].nunique() for c in cols],
                             'mean or top value': [round(d[c].mean(), 2) if pd.api.types.is_numeric_dtype(d[c]) and S.roles[c] != 'category'
                                                   else (str(d[c].mode().iloc[0])[:24] if d[c].notna().any() else '') for c in cols],
                             'min': [d[c].min() if pd.api.types.is_numeric_dtype(d[c]) else '' for c in cols],
                             'max': [d[c].max() if pd.api.types.is_numeric_dtype(d[c]) else '' for c in cols]}})
        dups = int(d.duplicated().sum())
        num = [c for c in cols if S.roles[c] in ('measure', 'rate') and pd.api.types.is_numeric_dtype(d[c])]
        r = d[num].corr() if len(num) > 1 else pd.DataFrame()
        pairs = [(a, b, r.loc[a, b]) for i, a in enumerate(num) for b in num[i + 1:] if abs(r.loc[a, b]) >= 0.9]
        alerts = []
        for c in cols:
            s = d[c]
            if s.isna().mean() > 0.2: alerts.append((c, 'missing %.0f%%' % (100 * s.isna().mean())))
            if s.nunique() <= 1: alerts.append((c, 'constant'))
            if S.roles[c] == 'category' and s.nunique() > 50: alerts.append((c, 'high cardinality (%d values)' % s.nunique()))
            if S.roles[c] == 'measure' and abs(s.skew()) > 2: alerts.append((c, 'skewed (skew %.1f)' % s.skew()))
            if S.roles[c] == 'text' and s.notna().any(): alerts.append((c, 'free text (%d distinct): listed, not grouped' % s.nunique()))
            if S.roles[c] == 'measure' and (s == 0).mean() > 0.3: alerts.append((c, '%.0f%% zeros' % (100 * (s == 0).mean())))
        for a, b, v in pairs: alerts.append((a, 'highly correlated with %s (r = %.2f)' % (b, v)))
        for c in cols:
            if S.roles[c] == 'id' and d[c].duplicated().any():
                vc = d[c].value_counts()
                alerts.append((c, 'id repeats: %d values, %.1f rows each on average, up to %d (%s)' % (len(vc), len(d) / len(vc), vc.iloc[0], vc.index[0])))
        coords = [c for c in cols if S.roles[c] == 'coord']
        if len(coords) == 2: alerts.append((coords[0], 'coordinates with %s: ask for a map' % coords[1]))
        filled = [100 - v for v in prof['missing %']]
        path = chart.bars([S.label(c)[:30] for c in cols], filled, path, unit='%',
                          title='{S.name}: what each column holds',
                          subtitle='Bar: share of rows filled in; number: rows filled. Red: under 80% filled. Table: type, unique values, typical value.',
                          n=[int(d[c].notna().sum()) for c in cols], colors=[chart.RED if v < 80 else chart.SLATE for v in filled])
        """)
        ns, code = run(code, S, path)
        roles = ns["prof"]["type"].value_counts().to_dict()
        miss = ns["prof"].sort_values("missing %", ascending=False).iloc[0]
        alerts = ns["alerts"]
        ans = "%s rows, %d columns (%s). %s. %s duplicate rows." % (
            f"{len(S.df):,}", len(ns["cols"]), ", ".join("%d %s" % (v, k) for k, v in roles.items()),
            ("Most missing: %s (%.0f%%)" % (miss["column"], miss["missing %"])) if miss["missing %"] > 0 else "Nothing is missing",
            f"{ns['dups']:,}")
        if alerts:
            ans += " Watch: " + "; ".join("%s %s" % (c, a) for c, a in alerts[:6]) + ("; %d more" % (len(alerts) - 6) if len(alerts) > 6 else "") + "."
        return {"title": "Overview of %s" % S.name, "answer": ans, "chart": ns["path"], "code": code, "table": ns["prof"],
                "table2": pd.DataFrame(alerts, columns=["column", "alert"]) if alerts else None,
                "method": [("alerts", "missing over 20%, constant, over 50 labels, skew over 2, over 30% zeros, |r| of 0.9 or more")]}

    def columns(self, sp, path):
        S = self.S
        code = blk(f"""
        cols = {self.shown_cols()!r}
        table = pd.DataFrame({{'column': cols, 'means': [S.label(c) for c in cols], 'role': [S.roles[c] for c in cols],
                              'dtype': [str(df[c].dtype) for c in cols], 'non-null': [int(df[c].notna().sum()) for c in cols],
                              'unique': [df[c].nunique() for c in cols],
                              'example': [', '.join(str(v)[:14] for v in df[c].dropna().drop_duplicates().head(3)) for c in cols]}})
        """)
        ns, code = run(code, S, path)
        t = ns["table"]
        return {"title": "Columns", "chart": None, "code": code, "table": t,
                "answer": "%d columns: %s." % (len(t), ", ".join("%s (%s)" % (c, r) for c, r in zip(t["column"], t["role"]))),
                "method": [("roles", "measure: a number to average; rate: 0/1; category: a label; ordinal: a small ordered number; time: a date")]}

    def shape(self, sp, path):
        S = self.S
        ns, code = run("rows, cols = df.shape", S, path)
        return {"title": "Shape", "chart": None, "code": code, "table": pd.DataFrame({"rows": [ns["rows"]], "columns": [ns["cols"]]}),
                "answer": "%s rows and %d columns. One row is one %s." % (f"{ns['rows']:,}", ns["cols"], S.rows_word.rstrip("s")), "method": []}

    def missing(self, sp, path):
        S = self.S
        cols = sp.get("cols") or self.shown_cols()
        code = blk(f"""
        cols = {cols!r}
        m = pd.DataFrame({{'column': cols, 'missing': [int(df[c].isna().sum()) for c in cols]}})
        m['missing %'] = (100 * m['missing'] / len(df)).round(2)
        m = m.sort_values('missing', ascending=False)
        shown = m[m['missing'] > 0]
        any_rows = int(df[cols].isna().any(axis=1).sum())
        path = chart.bars(list(shown['column']), list(shown['missing %']), path, unit='%', n=list(shown['missing']),
                          title='Missing values: {S.name}', subtitle='Share of rows with no value; number: rows missing. Red: the most missing.') if len(shown) else None
        """)
        ns, code = run(code, S, path)
        m = ns["m"]
        if not len(ns["shown"]):
            ans = "No missing values in %s." % (", ".join(cols) if len(cols) <= 3 else "any column")
        else:
            top = ns["shown"].iloc[0]
            ans = "%d of %d columns have missing values. Most: %s, %s missing (%.1f%%). %s rows (%.1f%%) miss at least one value." % (
                len(ns["shown"]), len(cols), top["column"], f"{int(top['missing']):,}", top["missing %"], f"{ns['any_rows']:,}",
                100 * ns["any_rows"] / len(S.df))
        return {"title": "Missing values", "answer": ans, "chart": ns["path"], "code": code, "table": m,
                "method": [("missing", "empty cells (NaN); a 0 or an empty string counts as a value")]}

    def duplicates(self, sp, path):
        S = self.S
        ids = [c for c in self.shown_cols() if S.roles.get(c) == "id"]
        code = blk(f"""
        cols = {self.shown_cols()!r}
        n_dup = int(df[cols].duplicated().sum())
        table = df.loc[df[cols].duplicated(keep=False), cols].head(20)
        keys = {{c: int(df[c].duplicated().sum()) for c in {ids!r}}}
        rest = [c for c in cols if c not in {ids!r}]
        n_same_but_id = int(df[rest].duplicated().sum()) - n_dup if rest and {ids!r} else 0
        """)
        ns, code = run(code, S, path)
        n = ns["n_dup"]
        ans = ("%s rows (%.2f%%) repeat an earlier row in every column." % (f"{n:,}", 100 * n / len(S.df))) if n else "No row repeats another in every column."
        keys = {k: v for k, v in ns["keys"].items() if v}
        if keys:
            ans += " Repeated ids: %s." % "; ".join("%s has %s repeats (it is a key with several rows each, or a join table)" % (k, f"{v:,}") for k, v in keys.items())
        if ns["n_same_but_id"] > 0:
            ans += " %s more rows match another in everything except the id." % f"{ns['n_same_but_id']:,}"
        return {"title": "Duplicate rows", "chart": None, "code": code, "table": ns["table"] if n else None, "answer": ans,
                "method": [("duplicate", "every column the same as an earlier row"), ("ids", "repeated values in id columns, counted apart")]}

    def _rows(self, how, sp, path):
        S = self.S
        n = sp.get("n") or 10
        f = sp.get("filters") or []
        pick = {"head": "d.head(%d)" % n, "tail": "d.tail(%d)" % n, "sample": "d.sample(min(%d, len(d)), random_state=0)" % n}[how]
        code = blk(f"""
        {self.where(f)}
        table = {pick}[{self.shown_cols()!r}]
        """)
        ns, code = run(code, S, path)
        word = {"head": "First", "tail": "Last", "sample": "A random"}[how]
        return {"title": "%s %d rows" % (word, n), "chart": None, "code": code, "table": ns["table"],
                "answer": "%s %d of %s %s%s." % (word, len(ns["table"]), f"{len(ns['d']):,}", S.rows_word,
                                                 (" (" + self.scope(f) + ")") if f else ""), "method": []}

    def head(self, sp, path):
        return self._rows("head", sp, path)

    def tail(self, sp, path):
        return self._rows("tail", sp, path)

    def sample(self, sp, path):
        return self._rows("sample", sp, path)

    def stats(self, sp, path):
        S = self.S
        cols = [c for c in (sp.get("cols") or self.num_cols()) if pd.api.types.is_numeric_dtype(S.df[c])]
        if not cols:
            return self.none("Summary statistics", "%s has no number columns to describe (%s). Try \u201cunique values per column\u201d or \u201ccounts\u201d."
                             % (S.name, ", ".join("%s: %s" % (c, S.roles[c]) for c in self.shown_cols())))
        code = blk(f"""
        cols = {cols!r}
        d = df[cols]
        table = d.describe(percentiles=[0.25, 0.5, 0.75]).T
        table.insert(1, 'missing %', (100 * d.isna().mean()).round(1))
        table['skew'] = d.skew()
        table['zeros %'] = (100 * (d == 0).mean()).round(1)
        table = table.round(2).reset_index().rename(columns={{'index': 'column'}})
        z = [(S.label(c), ((d[c] - d[c].mean()) / d[c].std()).dropna().values) for c in cols if d[c].std() > 0]
        z.sort(key=lambda g: -abs(pd.Series(g[1]).skew()))
        path = chart.box(z, path, title='Summary statistics: {S.name}',
                         subtitle='Every number column on one scale (standard deviations from its mean), most skewed first. Red: the most skewed.')
        """)
        ns, code = run(code, S, path)
        t = ns["table"]
        sk = t.reindex(t["skew"].abs().sort_values(ascending=False).index).iloc[0]
        return {"title": "Summary statistics", "chart": ns["path"], "code": code, "table": t,
                "answer": "%d number column%s. Most skewed: %s (skew %.1f, median %s vs mean %s)." % (
                    len(t), "" if len(t) == 1 else "s", sk["column"], sk["skew"], chart.fmt(sk["50%"]), chart.fmt(sk["mean"])),
                "method": [("chart", "each column standardized so they share one axis; whiskers 1st-99th percentile")]}

    def corr(self, sp, path):
        S = self.S
        cols = [c for c in self.num_cols() if S.df[c].nunique() > 2 or S.roles[c] == "rate"][:25]
        if len(cols) < 2:
            return self.none("Correlation matrix", "%s has %s number column%s: no pairs to correlate." % (S.name, len(cols) or "no", "" if len(cols) == 1 else "s"))
        code = blk(f"""
        cols = {cols!r}
        r = df[cols].corr()
        shown = r.copy()
        shown.index = shown.columns = [S.label(c)[:22] for c in cols]
        path = chart.heat(shown * 100, path, unit='r x 100', title='Correlations: {S.name}',
                          subtitle='Pearson r x 100 for each pair of number columns. Red: rise together; navy: one rises as the other falls.')
        pairs = pd.DataFrame([(a, b, r.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1:]], columns=['a', 'b', 'r'])
        pairs = pairs.reindex(pairs['r'].abs().sort_values(ascending=False).index).round(3)
        """)
        ns, code = run(code, S, path)
        p = ns["pairs"]
        top = "; ".join("%s and %s (r = %.2f)" % (S.label(a), S.label(b), v) for a, b, v in p.head(3).itertuples(index=False))
        exact = p[p["r"].abs() > 0.99]
        ans = "Strongest: %s." % top + (" %d pairs are near copies (|r| > 0.99)." % len(exact) if len(exact) else "")
        return {"title": "Correlation matrix", "answer": ans, "chart": ns["path"], "code": code, "table": p,
                "method": [("r", "Pearson, pairwise complete rows"), ("note", "r catches straight-line links only")]}

    def correlates(self, sp, path):
        S = self.S
        y = sp["metric"]
        nums = [c for c in self.num_cols() if c != y and S.df[c].nunique() > 1]
        cats = [c for c in self.cat_cols(30) if c != y and S.roles[c] == "category"]
        code = blk(f"""
        y = {y!r}
        rows = [(S.label(c), df[[y, c]].corr().iloc[0, 1], '') for c in {nums!r}]
        for c in {cats!r}:  # a label column: the correlation ratio eta (0 to 1), how much of y's variance its groups explain
            g = df[[y, c]].dropna()
            eta = np.sqrt(g.groupby(c, observed=True)[y].apply(lambda s: len(s) * (s.mean() - g[y].mean()) ** 2).sum() / ((g[y] - g[y].mean()) ** 2).sum())
            rows.append((S.label(c), eta, ' eta'))
        t = pd.DataFrame(rows, columns=['column', 'strength', 'kind']).dropna()
        t = t.reindex(t['strength'].abs().sort_values(ascending=False).index).head(20)
        path = chart.signed(list(t['column']), list(t['strength']), path, note=list(t['kind']),
                            title='What goes with {S.label(y)}', xlabel='Pearson r for numbers; eta (0 to 1) for labels',
                            subtitle='Each column against {S.label(y)}, strongest first. Red: goes up with it; navy: goes down.')
        """)
        ns, code = run(code, S, path)
        t = ns["t"]
        ans = "Strongest links with %s: %s. Links, not causes." % (S.label(y), "; ".join(
            "%s (%s%.2f)" % (c, "eta " if k else "r = ", v) for c, v, k in t.head(4).itertuples(index=False)))
        return {"title": "What goes with %s" % S.label(y), "answer": ans, "chart": ns["path"], "code": code,
                "table": t.round(3), "method": [("numbers", "Pearson r"), ("labels", "correlation ratio eta: share of variance the groups explain, square-rooted")]}

    def outliers(self, sp, path):
        S = self.S
        m = sp.get("metric")
        if m:
            code = blk(f"""
            {self.where(sp.get('filters') or [])}
            x = d[{m!r}].dropna()
            q1, q3 = x.quantile([0.25, 0.75])
            lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            out = d[(d[{m!r}] < lo) | (d[{m!r}] > hi)]
            z3 = int((((x - x.mean()) / x.std()).abs() > 3).sum())
            table = d.loc[(d[{m!r}] - x.median()).abs().sort_values(ascending=False).index[:10], {self.shown_cols()!r}]
            path = chart.box([({S.label(m)!r}, x.values)], path, unit={S.unit(m)!r}, clip=(0.5, 99.5),
                             title='Outliers in {S.label(m)}', subtitle='Box: middle half. Outliers by the usual rule: beyond 1.5 box-lengths from the box.')
            """)
            ns, code = run(code, S, path)
            x = ns["x"]
            ans = "%s rows (%.1f%%) fall outside %s to %s, the 1.5 x IQR fences; %s are more than 3 SD from the mean. Most extreme: %s." % (
                f"{len(ns['out']):,}", 100 * len(ns["out"]) / len(x), self.val(m, ns["lo"]), self.val(m, ns["hi"]), f"{ns['z3']:,}",
                self.val(m, x.loc[(x - x.median()).abs().idxmax()]))
            return {"title": "Outliers in %s" % S.label(m), "answer": ans, "chart": ns["path"], "code": code, "table": ns["table"],
                    "method": [("rule", "Tukey fences: below Q1 - 1.5 IQR or above Q3 + 1.5 IQR; also |z| > 3")]}
        cols = [c for c in self.num_cols() if S.roles[c] == "measure"]
        if not cols:
            return self.none("Outliers", "%s has no number columns, so no outliers to find." % S.name)
        code = blk(f"""
        rows = []
        for c in {cols!r}:
            x = df[c].dropna()
            q1, q3 = x.quantile([0.25, 0.75]); iqr = q3 - q1
            n = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())
            rows.append((c, n, 100 * n / max(len(x), 1), int((((x - x.mean()) / x.std()).abs() > 3).sum())))
        table = pd.DataFrame(rows, columns=['column', 'outliers (IQR)', 'percent', 'beyond 3 SD']).sort_values('percent', ascending=False).round(2)
        path = chart.bars([S.label(c) for c in table['column']], list(table['percent']), path, unit='%', n=list(table['outliers (IQR)']),
                          title='Outliers by column: {S.name}', subtitle='Share of values beyond 1.5 box-lengths from the middle half. Red: the most.')
        """)
        ns, code = run(code, S, path)
        t = ns["table"]
        top = t.iloc[0]
        return {"title": "Outliers", "chart": ns["path"], "code": code, "table": t,
                "answer": "Most outliers: %s, %s values (%.1f%%). Ask “outliers in <column>” to see the rows." % (top["column"], f"{int(top['outliers (IQR)']):,}", top["percent"]),
                "method": [("rule", "Tukey fences (1.5 IQR) and |z| > 3")]}

    def uniques(self, sp, path):
        S = self.S
        cols = sp.get("cols") or self.shown_cols()
        code = blk(f"""
        cols = {cols!r}
        table = pd.DataFrame({{'column': cols, 'unique': [df[c].nunique() for c in cols]}})
        table['unique %'] = (100 * table['unique'] / len(df)).round(2)
        table['values'] = [', '.join(str(v)[:16] for v in df[c].dropna().unique()[:6]) for c in cols]
        table = table.sort_values('unique', ascending=False)
        path = chart.bars([S.label(c) for c in table['column']], list(table['unique']), path, n=None,
                          title='Distinct values per column', subtitle='How many different values each column takes. Red: the most.') if len(cols) > 1 else None
        """)
        ns, code = run(code, S, path)
        t = ns["table"]
        if len(cols) == 1:
            ans = "%s has %s distinct values: %s%s." % (S.label(cols[0]), f"{int(t['unique'].iloc[0]):,}", t["values"].iloc[0],
                                                       ", ..." if t["unique"].iloc[0] > 6 else "")
        else:
            ans = "Most distinct: %s (%s). Fewest: %s (%s)." % (t["column"].iloc[0], f"{int(t['unique'].iloc[0]):,}", t["column"].iloc[-1], f"{int(t['unique'].iloc[-1]):,}")
        return {"title": "Distinct values", "answer": ans, "chart": ns["path"], "code": code, "table": t, "method": []}

    def constant(self, sp, path):
        S = self.S
        code = blk(f"""
        cols = {self.shown_cols()!r}
        top = {{c: df[c].value_counts(normalize=True, dropna=False).iloc[0] for c in cols}}
        table = pd.DataFrame({{'column': cols, 'unique': [df[c].nunique() for c in cols], 'top value share %': [round(100 * top[c], 1) for c in cols]}})
        table = table[(table['unique'] <= 1) | (table['top value share %'] >= 95)]
        """)
        ns, code = run(code, S, path)
        t = ns["table"]
        return {"title": "Near-constant columns", "chart": None, "code": code, "table": t if len(t) else None,
                "answer": ("%d columns are (almost) one value: %s." % (len(t), ", ".join(t["column"]))) if len(t) else "No column is constant; none has one value in 95% of rows.",
                "method": [("near-constant", "one value in 95% or more of rows")]}

    def memory(self, sp, path):
        S = self.S
        ns, code = run("mem = df.memory_usage(deep=True)\ntable = (mem / 1e6).round(3).rename('MB').reset_index().rename(columns={'index': 'column'})", S, path)
        return {"title": "Memory", "chart": None, "code": code, "table": ns["table"],
                "answer": "%.1f MB in memory for %s rows." % (ns["mem"].sum() / 1e6, f"{len(S.df):,}"), "method": []}

    def cluster(self, sp, path):
        S = self.S
        cols = [c for c in self.num_cols(0.2) if S.roles[c] == "measure" and S.df[c].nunique() > 2][:12]
        if len(cols) < 2:
            return self.none("Clusters", "Clustering needs at least 2 number columns with few gaps; %s has %d." % (S.name, len(cols)))
        code = blk(f"""
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        from sklearn.metrics import silhouette_score
        cols = {cols!r}
        p = df[cols].dropna()
        p = p.sample(min(len(p), 20000), random_state=0)
        Z = (p - p.mean()) / p.std()
        fit_on = Z.sample(min(len(Z), 5000), random_state=1)  # k is chosen on a sample: quick on a small server
        def score(k):
            lab_ = KMeans(k, n_init=3, random_state=0).fit_predict(fit_on)
            return silhouette_score(fit_on, lab_, sample_size=2000, random_state=0) if len(set(lab_)) > 1 else -1
        scores = {{k: score(k) for k in range(2, 7)}}  # silhouette on 2,000 rows: its distance matrix stays small on a 512 MB server
        k = max(scores, key=scores.get)
        km = KMeans(k, n_init=4, random_state=0).fit(Z)
        lab = km.labels_
        xy = PCA(2, random_state=0).fit_transform(Z)
        prof = p.groupby(lab).mean().round(2)
        prof.insert(0, 'rows', np.bincount(lab))
        zmean = Z.groupby(lab).mean()
        names = ['cluster %d: ' % (i + 1) + ', '.join(('high ' if zmean.loc[i, c] > 0 else 'low ') + S.label(c)
                 for c in zmean.loc[i].abs().sort_values(ascending=False).index[:2]) for i in range(k)]
        path = chart.clusters(xy, lab, names, path, title='Groups in {S.name}: %d clusters' % k,
                              subtitle='k-means on the standardized number columns; k chosen by silhouette. Each dot is one row, placed by its two main components.')
        """)
        ns, code = run(code, S, path)
        prof = ns["prof"].reset_index().rename(columns={"index": "cluster"})
        prof["cluster"] = ns["names"]
        ans = "%d groups (silhouette %.2f). %s." % (ns["k"], ns["scores"][ns["k"]], "; ".join(
            "%s (%s rows)" % (n, f"{int(r):,}") for n, r in zip(ns["names"], prof["rows"])))
        return {"title": "Clusters", "answer": ans, "chart": ns["path"], "code": code, "table": prof,
                "method": [("columns", ", ".join(cols)), ("method", "k-means on z-scores, k from 2 to 6 by silhouette on 3,000 rows"),
                           ("sample", "up to 20,000 complete rows")]}

    # ---- one column

    def counts(self, sp, path):
        S = self.S
        g, f = sp["group"], sp.get("filters") or []
        code = blk(f"""
        {self.where(f)}
        vc = d[{g!r}].value_counts(dropna=False)
        table = vc.rename('{S.rows_word}').to_frame()
        table['share %'] = (100 * table.iloc[:, 0] / len(d)).round(1)
        table = table.reset_index().rename(columns={{'index': {g!r}}})
        shown = table.head(20)
        path = chart.bars([str(v) for v in shown.iloc[:, 0]], list(shown['share %']), path, unit='%', n=list(shown.iloc[:, 1]),
                          title={("%s: how many %s in each" % (S.label(g).capitalize(), S.rows_word))!r},
                          subtitle={("Share of %s in each value%s. Red: the most common." % (self.scope(f), ", top 20" if S.df[g].nunique() > 20 else ""))!r})
        """)
        ns, code = run(code, S, path)
        t = ns["table"]
        miss = int(ns["d"][g].isna().sum())
        ans = "%s has %d values. Most common: %s, %s (%.1f%%). Least: %s, %s.%s" % (
            S.label(g).capitalize(), ns["vc"].size, t.iloc[0, 0], f"{int(t.iloc[0, 1]):,}", t["share %"].iloc[0],
            t.iloc[-1, 0], f"{int(t.iloc[-1, 1]):,}", (" %s missing." % f"{miss:,}") if miss else "")
        return {"title": "Counts of %s" % S.label(g), "answer": ans, "chart": ns["path"], "code": code, "table": t,
                "method": [("shares", "of all rows in scope, missing included")]}

    def quantiles(self, sp, path):
        S = self.S
        m, f = sp["metric"], sp.get("filters") or []
        k = self.scale(m)
        code = blk(f"""
        {self.where(f)}
        x = d[{m!r}].dropna() * {k}
        qs = [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1]
        table = pd.DataFrame({{'percentile': ['min', '1st', '5th', '10th', '25th (Q1)', '50th (median)', '75th (Q3)', '90th', '95th', '99th', 'max'],
                              'value': x.quantile(qs).values.round(2)}})
        path = chart.ecdf(x.values, path, unit={S.unit(m)!r}, marks=[('Q1', 25), ('median', 50), ('Q3', 75), ('90th', 90)],
                          title={("Percentiles of %s: %s" % (S.label(m), self.scope(f)))!r},
                          subtitle='The line: what share of rows are at or below each value.')
        """)
        ns, code = run(code, S, path)
        x = ns["x"]
        q = x.quantile([0, 0.25, 0.5, 0.75, 1])
        u = S.unit(m) if k == 1 else "%"
        ans = "Range %s to %s. Quartiles %s, %s (median), %s; IQR %s." % tuple(chart.fmt(v, u) for v in (q[0], q[1], q[0.25], q[0.5], q[0.75], q[0.75] - q[0.25]))
        return {"title": "Percentiles of %s" % S.label(m), "answer": ans, "chart": ns["path"], "code": code, "table": ns["table"], "method": []}

    def normality(self, sp, path):
        S = self.S
        m, f = sp["metric"], sp.get("filters") or []
        code = blk(f"""
        {self.where(f)}
        x = d[{m!r}].dropna()
        skew, kurt = x.skew(), x.kurt()
        k2, p = stats.normaltest(x)
        sw = stats.shapiro(x.sample(min(len(x), 5000), random_state=0)).pvalue
        log_skew = np.log1p(x).skew() if (x >= 0).all() else np.nan
        path = chart.qq(x.values, path, unit={S.unit(m)!r}, title={("Is %s normally distributed?" % S.label(m))!r},
                        subtitle='Dots on the red line: normal. Dots bending up at the right: a long right tail.')
        """)
        ns, code = run(code, S, path)
        sk = ns["skew"]
        shape = "close to normal" if abs(sk) < 0.5 and abs(ns["kurt"]) < 1 else ("right-skewed" if sk > 0 else "left-skewed")
        ans = "%s is %s (skew %.2f, excess kurtosis %.2f). D'Agostino test p %s; Shapiro-Wilk p %s.%s%s" % (
            S.label(m).capitalize(), shape, sk, ns["kurt"], pv_(ns["p"]), pv_(ns["sw"]),
            " With this many rows the tests flag even tiny departures; the Q-Q plot and skew matter more." if len(ns["x"]) > 5000 else "",
            (" A log makes the skew %.2f." % ns["log_skew"]) if sk > 1 and ns["log_skew"] == ns["log_skew"] else "")
        tab = pd.DataFrame({"statistic": ["n", "skew", "excess kurtosis", "D'Agostino p", "Shapiro-Wilk p (5,000 rows)", "skew after log"],
                            "value": [f"{len(ns['x']):,}", "%.3f" % sk, "%.3f" % ns["kurt"], pv_(ns["p"]), pv_(ns["sw"]),
                                      "%.3f" % ns["log_skew"] if ns["log_skew"] == ns["log_skew"] else "n/a"]})
        return {"title": "Normality of %s" % S.label(m), "answer": ans, "chart": ns["path"], "code": code, "table": tab, "method": []}

    def box(self, sp, path):
        S = self.S
        m, g, f = sp["metric"], sp.get("group"), sp.get("filters") or []
        k = self.scale(m)
        if g:
            code = blk(f"""
            {self.where(f)}
            keep = d[{g!r}].value_counts().head(12).index
            groups = [(str(v), (s[{m!r}].dropna() * {k}).values) for v, s in d[d[{g!r}].isin(keep)].groupby({g!r}, observed=True)]
            groups = [x for x in groups if len(x[1]) >= 5]
            groups.sort(key=lambda x: -np.median(x[1]))
            """)
        else:
            code = blk(f"""
            {self.where(f)}
            groups = [({S.label(m)!r}, (d[{m!r}].dropna() * {k}).values)]
            """)
        code += blk(f"""
        table = pd.DataFrame([(n, len(v), *np.percentile(v, [25, 50, 75]).round(2)) for n, v in groups], columns=['group', 'n', 'Q1', 'median', 'Q3'])
        path = chart.box(groups, path, unit={S.unit(m) if k == 1 else '%'!r},
                         title={("Box plot of %s%s: %s" % (S.label(m), (" by " + S.label(g)) if g else "", self.scope(f)))!r},
                         subtitle='Sorted by median; red: the highest.')
        """)
        ns, code = run(code, S, path)
        t = ns["table"]
        ans = ("Highest median: %s, %s. Lowest: %s, %s." % (t["group"].iloc[0], chart.fmt(t["median"].iloc[0], S.unit(m)), t["group"].iloc[-1],
                                                           chart.fmt(t["median"].iloc[-1], S.unit(m)))) if g else \
              "Median %s; middle half %s to %s." % (chart.fmt(t["median"].iloc[0], S.unit(m)), chart.fmt(t["Q1"].iloc[0], S.unit(m)), chart.fmt(t["Q3"].iloc[0], S.unit(m)))
        return {"title": "Box plot of %s" % S.label(m), "answer": ans, "chart": ns["path"], "code": code, "table": t, "method": []}

    def rows(self, sp, path):
        S = self.S
        m, f, n = sp.get("metric"), sp.get("filters") or [], sp.get("n") or 10
        asc = sp.get("order") == "asc"
        order = ".sort_values(%r, ascending=%s)" % (m, asc) if m else ""
        code = blk(f"""
        {self.where(f)}
        table = d{order}.head({n})[{self.shown_cols()!r}]
        """)
        ns, code = run(code, S, path)
        what = ("%s %d by %s" % ("Lowest" if asc else "Highest", len(ns["table"]), S.label(m))) if m else "First %d" % len(ns["table"])
        return {"title": what, "chart": None, "code": code, "table": ns["table"],
                "answer": "%s of %s %s%s." % (what, f"{len(ns['d']):,}", S.rows_word, (" (" + self.scope(f) + ")") if f else ""),
                "method": []}

    # ---- two labels

    def crosstab(self, sp, path):
        S = self.S
        a, b, f = sp["group"], sp["group2"], sp.get("filters") or []
        code = blk(f"""
        {self.where(f)}
        ka = d[{a!r}].value_counts().head(15).index
        kb = d[{b!r}].value_counts().head(15).index
        d = d[d[{a!r}].isin(ka) & d[{b!r}].isin(kb)]
        counts = pd.crosstab(d[{a!r}], d[{b!r}])
        share = (100 * counts.div(counts.sum(axis=1), axis=0)).round(1)
        chi2, p, dof, _ = stats.chi2_contingency(counts)
        v = np.sqrt(chi2 / (counts.values.sum() * (min(counts.shape) - 1)))
        lean = share - share.mean()
        path = chart.heat(share, path, unit='% of row', xlabel={S.label(b)!r}, ylabel={S.label(a)!r}, color_by=lean,
                          color_unit='lean vs column average (points)',
                          title={("%s by %s: %s" % (S.label(a).capitalize(), S.label(b), self.scope(f)))!r},
                          subtitle='Numbers: % of each {S.label(a)} row in each {S.label(b)} (rows add to 100). Colour: how far a cell leans from its column average.')
        """)
        ns, code = run(code, S, path)
        sh = ns["share"]
        dev = (sh - sh.mean()).stack()
        (ra, cb) = dev.idxmax()
        strength = "strong" if ns["v"] >= 0.3 else "moderate" if ns["v"] >= 0.1 else "weak"
        ans = "A %s link (Cramer's V %.2f; chi-square p %s). Biggest lean: %s has %.1f%% %s, vs %.1f%% on average." % (
            strength, ns["v"], pv_(ns["p"]), ra, sh.loc[ra, cb], cb, sh[cb].mean())
        t = ns["counts"].copy()
        t.columns = [str(c) for c in t.columns]
        return {"title": "%s by %s" % (S.label(a), S.label(b)), "answer": ans, "chart": ns["path"], "code": code,
                "table": t.reset_index(), "table2": sh.reset_index(),
                "method": [("test", "chi-square test of independence; Cramer's V for strength (0 none, 1 complete)")]}


    def map(self, sp, path):
        S = self.S
        coords = [c for c in S.df.columns if S.roles.get(c) == "coord"]
        lat = next((c for c in coords if c.lower().startswith("lat")), None)
        lon = next((c for c in coords if c != lat), None)
        if not (lat and lon):
            return self.none("Map", "%s has no latitude and longitude columns to map." % S.name)
        f = sp.get("filters") or []
        place = next((c for c in S.df.columns if S.roles.get(c) == "category" and re.search(r"country|state|region|city", c.lower())), None)
        code = blk(f"""
        {self.where(f)}
        p = d[[{lat!r}, {lon!r}]].dropna()
        path = chart.world(p[{lon!r}].values, p[{lat!r}].values, path,
                           title={("Where the %s are: %s" % (S.rows_word, self.scope(f)))!r},
                           subtitle='Each hexagon counts the rows inside it (log scale); grey: land.')
        top = d[{place!r}].value_counts().head(10) if {place!r} else None
        """)
        ns, code = run(code, S, path)
        p = ns["p"]
        ans = "%s of %s rows have coordinates, from latitude %.0f to %.0f and longitude %.0f to %.0f." % (
            f"{len(p):,}", f"{len(ns['d']):,}", p[lat].min(), p[lat].max(), p[lon].min(), p[lon].max())
        top = ns["top"]
        if top is not None and len(top):
            ans += " Most rows: %s." % ", ".join("%s (%s)" % (k, f"{v:,}") for k, v in top.head(5).items())
        return {"title": "Map", "answer": ans, "chart": ns["path"], "code": code,
                "table": top.rename(S.rows_word).reset_index() if top is not None else None, "method": [("map", "equirectangular; land from Natural Earth 1:110m")]}


def pv_(p):
    return "< 0.001" if p < 0.001 else "= %.3f" % p

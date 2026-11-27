"""One chart per answer, in one house style: white, large, small text, 2-4 colours each with a reason,
legends outside the plot, the last point of a line labelled, title and subtitle never overlapping."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

RED, NAVY, TEAL, SLATE, LIGHT, FAINT = "#E60023", "#0a3069", "#0d9488", "#64748b", "#cbd5e1", "#eef2f6"
SERIES = [RED, NAVY, TEAL, SLATE, "#b45309", "#7c3aed"]
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#fde2e6", "#f7768b", RED, "#8a0015"])
DIV = LinearSegmentedColormap.from_list("div", [NAVY, "#9fb3d1", "#ffffff", "#f7a3b0", RED])

# the house font ships with the code, so a server without it draws the same charts
import os as _os
from matplotlib import font_manager as _fm
for _f in sorted(_os.listdir(_os.path.join(_os.path.dirname(__file__), "..", "fonts"))) if _os.path.isdir(_os.path.join(_os.path.dirname(__file__), "..", "fonts")) else []:
    _fm.fontManager.addfont(_os.path.join(_os.path.dirname(__file__), "..", "fonts", _f))

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": LIGHT, "axes.linewidth": 0.8, "axes.labelcolor": "#334155", "xtick.color": "#475569",
    "ytick.color": "#475569", "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "legend.frameon": False, "legend.fontsize": 8.5, "font.style": "normal",
})


def new(title, subtitle, w=12, h=6.0, right=0.98):
    """margins in inches, so a short chart keeps its title, subtitle and axis label whole"""
    fig, ax = plt.subplots(figsize=(w, h))
    fig.text(0.01, 1 - 0.18 / h, title, fontsize=13.5, fontweight=600, color="#0f172a", va="top")
    fig.text(0.01, 1 - 0.47 / h, subtitle, fontsize=9.5, color=SLATE, va="top")
    fig.subplots_adjust(top=1 - 0.95 / h, left=0.08, right=right, bottom=0.62 / h)
    return fig, ax


def nth(p):
    p = float(p)
    s = ("%g" % p)
    if p != int(p):
        return s + "th"
    return s + {1: "st", 2: "nd", 3: "rd"}.get(int(p) % 10 if int(p) % 100 not in (11, 12, 13) else 0, "th")


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=FAINT, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def fmt(v, unit=""):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    a = abs(v)
    s = "%.0f" % v if a >= 100 else "%.1f" % v if a >= 1 else "%.2f" % v
    if a >= 10000:
        s = "%.1fk" % (v / 1000) if a < 1e6 else "%.2fM" % (v / 1e6)
    return s + ("%" if unit == "%" else (" " + unit if unit else ""))


def bars(labels, values, path, title, subtitle, unit="", lo=None, hi=None, n=None, ref=None, ref_label="overall",
         horizontal=True, highlight="max", colors=None):
    k = len(labels)
    vals = np.asarray(values, float)
    hi_i = int(np.nanargmax(vals)) if highlight == "max" else int(np.nanargmin(vals))
    colors = colors or [RED if i == hi_i else SLATE for i in range(k)]
    if horizontal:
        fig, ax = new(title, subtitle, h=max(3.6, 0.36 * k + 1.6))
        fig.subplots_adjust(left=min(0.34, 0.035 + 0.0068 * max(len(str(l)) for l in labels)))
        y = np.arange(k)[::-1]
        ax.barh(y, vals, color=colors, height=0.68, alpha=0.92)
        if lo is not None:
            ax.errorbar(vals, y, xerr=[vals - np.asarray(lo), np.asarray(hi) - vals], fmt="none", ecolor="#0f172a",
                        elinewidth=0.8, capsize=2)
        ax.set_yticks(y, labels)
        top = np.nanmax(hi if hi is not None else vals)
        for yi, v, i in zip(y, vals, range(k)):
            end = (hi[i] if hi is not None else v)
            txt = fmt(v, unit) + ("   n=%s" % f"{n[i]:,}" if n is not None else "")
            ax.text(max(end, 0) + top * 0.012, yi, txt, va="center", fontsize=8, color="#334155",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)
        ax.set_xlim(min(0, np.nanmin(vals) * 1.15), top * 1.22)
        if ref is not None:
            ax.axvline(ref, color=NAVY, linestyle=(0, (3, 2)), linewidth=1)
            ax.text(ref, k - 0.35, " %s %s" % (ref_label, fmt(ref, unit)), color=NAVY, fontsize=8, va="bottom")
        ax.set_xlabel(unit_label(unit))
        grid(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    else:
        fig, ax = new(title, subtitle)
        x = np.arange(k)
        ax.bar(x, vals, color=colors, width=0.72, alpha=0.92)
        if lo is not None:
            ax.errorbar(x, vals, yerr=[vals - np.asarray(lo), np.asarray(hi) - vals], fmt="none", ecolor="#0f172a",
                        elinewidth=0.8, capsize=2)
        ax.set_xticks(x, labels)
        tops = np.asarray(hi) if hi is not None else vals
        for xi, v, t in zip(x, vals, tops):  # the value sits above its interval, never on it
            ax.annotate(fmt(v, unit), (xi, max(t, v, 0)), xytext=(0, 4), textcoords="offset points", ha="center",
                        fontsize=8, color="#334155", fontweight=600 if v == vals[hi_i] else 400,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        ax.set_ylim(min(0, np.nanmin(vals) * 1.15), np.nanmax(tops) * 1.12)
        if ref is not None:
            ax.axhline(ref, color=NAVY, linestyle=(0, (3, 2)), linewidth=1, zorder=0)
            ax.annotate("%s %s" % (ref_label, fmt(ref, unit)), (-0.5, ref), xytext=(2, 3), textcoords="offset points",
                        color=NAVY, fontsize=8, va="bottom", ha="left", bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        ax.set_ylabel(unit_label(unit))
        grid(ax, "y")
    return save(fig, path)


def lollipop(labels, values, path, title, subtitle, unit="", n=None):
    k = len(labels)
    fig, ax = new(title, subtitle, h=max(3.6, 0.34 * k + 1.6))
    fig.subplots_adjust(left=0.2)
    y = np.arange(k)[::-1]
    v = np.asarray(values, float)
    ax.hlines(y, 0, v, color=LIGHT, linewidth=2)
    ax.scatter(v, y, s=60, color=[RED] + [NAVY] * (k - 1), zorder=3)
    for yi, vi, i in zip(y, v, range(k)):
        ax.annotate(fmt(vi, unit) + (" (%s)" % n[i] if n is not None else ""), (vi, yi), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8, color="#334155")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, v.max() * 1.18)
    ax.set_xlabel(unit_label(unit))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    grid(ax, "x")
    return save(fig, path)


def lines(series, path, title, subtitle, unit="", xlabel="", xticks=None):
    """series: [(name, x, y)]; each line labelled at its last point; the first series is the key one"""
    fig, ax = new(title, subtitle, right=0.86)
    many = len(series) > 1
    for i, (name, x, y) in enumerate(series):
        c = SERIES[i % len(SERIES)] if many else RED
        ax.plot(x, y, color=c, linewidth=2 if i == 0 or not many else 1.6, marker="o" if len(x) <= 31 else None,
                markersize=3.5)
        ax.annotate(("%s  " % name if many else "") + fmt(float(y[-1]), unit), (x[-1], y[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=c, fontweight=600,
                    annotation_clip=False)
    if not many:
        name, x, y = series[0]
        i, j = int(np.nanargmax(y)), int(np.nanargmin(y))
        last = len(y) - 1  # the last point already carries its label
        if i != last:
            ax.annotate("peak " + fmt(float(y[i]), unit), (x[i], y[i]), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=8, color=NAVY)
        if j != last:
            ax.annotate("low " + fmt(float(y[j]), unit), (x[j], y[j]), xytext=(0, -14), textcoords="offset points",
                        ha="center", fontsize=8, color=NAVY)
    if xticks is not None:
        ax.set_xticks(*xticks)
    ax.set_ylabel(unit_label(unit))
    ax.set_xlabel(xlabel)
    grid(ax, "y")
    return save(fig, path)


def ridges(groups, path, title, subtitle, unit="", clip=(1, 99)):
    """groups: [(name, values)], one density each, the median marked; the first group is drawn red"""
    from scipy.stats import gaussian_kde
    allv = np.concatenate([g for _, g in groups])
    lo, hi = np.percentile(allv, clip)
    xs = np.linspace(lo, hi, 400)
    k = len(groups)
    fig, ax = new(title, subtitle, h=max(3.8, 0.55 * k + 2.2))
    fig.subplots_adjust(left=0.18)
    for i, (name, v) in enumerate(groups):
        v = v[(v >= lo) & (v <= hi)]
        sample = v if len(v) <= 20000 else np.random.default_rng(0).choice(v, 20000, replace=False)
        dens = gaussian_kde(sample, bw_method=0.12)(xs)
        dens = dens / dens.max() * 0.85
        base = k - 1 - i
        c = RED if i == 0 else (NAVY if k == 2 else SLATE)
        ax.fill_between(xs, base, base + dens, color=c, alpha=0.28, linewidth=0)
        ax.plot(xs, base + dens, color=c, linewidth=1.2)
        med = np.median(v)
        ax.vlines(med, base, base + 0.9, color=c, linewidth=1.6)
        ax.annotate("median " + fmt(med, unit), (med, base + 0.9), xytext=(4, -2), textcoords="offset points",
                    fontsize=8, color=c, va="top")
    ax.set_yticks(np.arange(k)[::-1] + 0.3, [g[0] for g in groups])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(lo, hi)
    ax.set_xlabel(unit_label(unit) + "  (%s-%s percentile shown)" % (nth(clip[0]), nth(clip[1])))
    grid(ax, "x")
    return save(fig, path)


def hist(x, path, title, subtitle, unit="", marks=(), clip=(0.5, 99.5)):
    lo, hi = np.percentile(x, clip)
    fig, ax = new(title, subtitle)
    v = x[(x >= lo) & (x <= hi)]
    ax.hist(v, bins=70, color=SLATE, alpha=0.55, edgecolor="white", linewidth=0.3)
    top = ax.get_ylim()[1]
    marks = [(nm, v) for nm, v in marks if lo <= v <= hi]
    for i, (name, val) in enumerate(marks):
        c = RED if i == 0 else NAVY
        ax.axvline(val, color=c, linewidth=1.6, linestyle="-" if i == 0 else (0, (3, 2)))
        ax.text(val, top * (0.97 - 0.07 * i), "  %s %s" % (name, fmt(val, unit)), color=c, fontsize=8.5,
                fontweight=600, va="top")
    ax.set_xlim(lo, hi)
    ax.set_xlabel(unit_label(unit) + "  (%s-%s percentile shown)" % (nth(clip[0]), nth(clip[1])))
    ax.set_ylabel("count")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    grid(ax, "y")
    return save(fig, path)


def relation(x, y, path, title, subtitle, xunit="", yunit="", xlabel="", ylabel="", fit=None):
    fig, ax = new(title, subtitle, right=0.9)
    xl, xh = np.percentile(x, [0.5, 99.5])
    yl, yh = np.percentile(y, [0.5, 99.5])
    m = (x >= xl) & (x <= xh) & (y >= yl) & (y <= yh)
    hb = ax.hexbin(x[m], y[m], gridsize=60, cmap=LinearSegmentedColormap.from_list("h", ["#f1f5f9", "#9fb3d1", NAVY]),
                   bins="log", mincnt=1, linewidths=0)
    q = np.unique(np.percentile(x[m], np.linspace(0, 100, 21)))
    idx = np.digitize(x[m], q[1:-1])
    bx = [x[m][idx == i].mean() for i in range(len(q) - 1) if (idx == i).any()]
    by = [y[m][idx == i].mean() for i in range(len(q) - 1) if (idx == i).any()]
    ax.plot(bx, by, color=RED, linewidth=2, marker="o", markersize=3.5, label="average in each 5% slice of x")
    ax.annotate(fmt(by[-1], yunit), (bx[-1], by[-1]), xytext=(6, 0), textcoords="offset points", color=RED,
                fontsize=8.5, fontweight=600, va="center")
    if fit is not None:
        xs = np.array([xl, xh])
        ax.plot(xs, fit[0] + fit[1] * xs, color=TEAL, linewidth=1.2, linestyle=(0, (4, 2)), label="straight-line fit")
    cax = fig.add_axes([0.915, 0.18, 0.012, 0.5])
    cb = fig.colorbar(hb, cax=cax)
    cb.set_label("rows (log)", fontsize=8)
    cb.outline.set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.07), ncol=2, fontsize=8)
    ax.set_xlabel(xlabel + (" (%s)" % xunit if xunit else ""))
    ax.set_ylabel(ylabel + (" (%s)" % yunit if yunit else ""))
    return save(fig, path)


def heat(table, path, title, subtitle, unit="", xlabel="", ylabel="", color_by=None, color_unit=None):
    """color_by: a table of the same shape that sets the colours (a lean from the average); the numbers shown stay table's"""
    import textwrap as _tw
    rows, cols = table.shape
    wrap = max(6, int(110 / max(cols, 1)))  # long column names break into lines instead of running into each other
    table = table.copy()
    table.columns = ["\n".join(_tw.wrap(str(c), wrap, break_long_words=False)) or str(c) for c in table.columns]
    lines = max(str(c).count("\n") + 1 for c in table.columns)
    fig, ax = new(title, subtitle, h=max(3.6, 0.32 * rows + 1.8 + 0.14 * lines), right=0.9)
    fig.subplots_adjust(left=min(0.3, 0.03 + 0.0068 * max(len(str(r)) for r in table.index)), bottom=(0.5 + 0.15 * lines) / max(3.6, 0.32 * rows + 1.8 + 0.14 * lines))
    v = table.values.astype(float)
    cv = color_by.values.astype(float) if color_by is not None else v
    signed_ = np.nanmin(cv) < 0
    lim = np.nanmax(abs(cv))
    lo_, hi_ = (-lim, lim) if signed_ else (np.nanmin(cv), np.nanmax(cv))
    im = ax.imshow(cv, aspect="auto", cmap=DIV if signed_ else SEQ, interpolation="nearest", vmin=lo_, vmax=hi_)
    ax.set_xticks(range(cols), [str(c) for c in table.columns], fontsize=7.5 if cols > 8 else 8.5)
    ax.set_yticks(range(rows), [str(r) for r in table.index])
    if rows * cols <= 300:
        for i in range(rows):
            for j in range(cols):
                if not np.isnan(v[i, j]):
                    # white text only on a dark cell: far from the middle of the colour scale
                    pos = abs(cv[i, j]) / lim if signed_ else (cv[i, j] - lo_) / ((hi_ - lo_) or 1)
                    ax.text(j, i, ("%.1f" if abs(v[i, j]) < 10 and v[i, j] != int(v[i, j]) else "%.0f") % v[i, j], ha="center", va="center",
                            fontsize=6.5 if rows * cols > 60 else 8, color="white" if pos > 0.62 else "#334155")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cax = fig.add_axes([0.915, 0.2, 0.012, 0.5])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(color_unit or unit_label(unit), fontsize=8)
    cb.outline.set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return save(fig, path)


def coefs(names, est, lo, hi, path, title, subtitle, xlabel, log=False):
    k = len(names)
    fig, ax = new(title, subtitle, h=max(3.8, 0.3 * k + 1.8), right=0.97)
    fig.subplots_adjust(left=0.24)
    y = np.arange(k)[::-1]
    ref = 1 if log else 0
    est, lo, hi = map(np.asarray, (est, lo, hi))
    c = [RED if e > ref else NAVY for e in est]
    ax.hlines(y, lo, hi, color=c, linewidth=1.6, alpha=0.7)
    ax.scatter(est, y, color=c, s=34, zorder=3)
    ax.axvline(ref, color=SLATE, linewidth=0.8)
    for yi, e, h in zip(y, est, hi):
        ax.annotate(("x%.2f" if log else "%+.2f") % e, (max(h, e), yi), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color="#334155")
    if log:
        ax.set_xscale("log")
        lo_, hi_ = ax.get_xlim()
        ticks = [t for t in (0.1, 0.2, 0.25, 0.33, 0.5, 0.67, 1, 1.5, 2, 3, 4, 5, 10) if lo_ <= t <= hi_]
        ax.set_xticks(ticks, ["x%g" % t for t in ticks])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)
    grid(ax, "x")
    return save(fig, path)


def unit_label(unit):
    return {"min": "minutes", "mi": "miles", "%": "percent", "F": "degrees F", "mph": "mph", "in": "inches"}.get(unit, unit)


def box(groups, path, title, subtitle, unit="", clip=(1, 99)):
    """groups: [(name, values)]; one horizontal box each (median, middle half, 1st-99th percentile whiskers), sorted"""
    k = len(groups)
    fig, ax = new(title, subtitle, h=max(3.2, 0.42 * k + 1.8))
    fig.subplots_adjust(left=0.2)
    for i, (name, v) in enumerate(groups):
        y = k - 1 - i
        q = np.percentile(v, [clip[0], 25, 50, 75, clip[1]])
        c = RED if i == 0 else SLATE
        ax.hlines(y, q[0], q[4], color=c, linewidth=1)
        ax.add_patch(matplotlib.patches.Rectangle((q[1], y - 0.3), q[3] - q[1], 0.6, facecolor=c, alpha=0.25, edgecolor=c))
        ax.vlines(q[2], y - 0.3, y + 0.3, color=c, linewidth=2)
        ax.annotate(fmt(q[2], unit), (q[2], y + 0.3), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.5, color=c)
    ax.set_yticks(range(k)[::-1], [g[0] for g in groups])
    ax.set_ylim(-0.7, k - 0.3)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(unit_label(unit) + "  (box: middle half; line: median; whiskers: %s-%s percentile)" % (nth(clip[0]), nth(clip[1])))
    grid(ax, "x")
    return save(fig, path)


def signed(labels, values, path, title, subtitle, xlabel, note=None):
    """values from -1 to 1, sorted by size; red positive, navy negative"""
    k = len(labels)
    fig, ax = new(title, subtitle, h=max(3.2, 0.32 * k + 1.6))
    fig.subplots_adjust(left=0.24)
    y = np.arange(k)[::-1]
    v = np.asarray(values, float)
    ax.barh(y, v, color=[RED if x > 0 else NAVY for x in v], height=0.66, alpha=0.88)
    for yi, x, i in zip(y, v, range(k)):
        ax.text(x + (0.015 if x >= 0 else -0.015), yi, "%+.2f%s" % (x, note[i] if note else ""), va="center",
                ha="left" if x >= 0 else "right", fontsize=8, color="#334155")
    ax.axvline(0, color=SLATE, linewidth=0.8)
    ax.set_yticks(y, labels)
    ax.set_xlim(min(-0.1, v.min() * 1.3), max(0.1, v.max() * 1.3))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)
    grid(ax, "x")
    return save(fig, path)


def qq(x, path, title, subtitle, unit=""):
    from scipy import stats as _st
    v = np.sort(np.asarray(x, float))
    if len(v) > 4000:
        v = v[np.linspace(0, len(v) - 1, 4000).astype(int)]
    theo = _st.norm.ppf((np.arange(1, len(v) + 1) - 0.5) / len(v))
    fig, ax = new(title, subtitle, w=12, h=6)
    ax.scatter(theo, v, s=6, color=NAVY, alpha=0.5, linewidths=0)
    mu, sd = np.mean(x), np.std(x)
    ax.plot([theo[0], theo[-1]], [mu + sd * theo[0], mu + sd * theo[-1]], color=RED, linewidth=1.6, label="where a normal curve would put them")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.06), fontsize=8)
    ax.set_xlabel("normal quantile (standard deviations from the mean)")
    ax.set_ylabel(unit_label(unit))
    grid(ax, "y")
    return save(fig, path)


def ecdf(x, path, title, subtitle, unit="", marks=()):
    v = np.sort(np.asarray(x, float))
    p = np.arange(1, len(v) + 1) / len(v) * 100
    fig, ax = new(title, subtitle)
    ax.plot(v, p, color=NAVY, linewidth=1.8)
    for name, q in marks:
        val = np.percentile(v, q)
        ax.plot([val, val], [0, q], color=RED, linewidth=0.8, linestyle=(0, (3, 2)))
        ax.annotate("%s %s" % (name, fmt(val, unit)), (val, q), xytext=(4, -10), textcoords="offset points", fontsize=8, color=RED)
    lo, hi = np.percentile(v, [0.5, 99.5])
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 101)
    ax.set_ylabel("percent of rows at or below")
    ax.set_xlabel(unit_label(unit) + "  (0.5th-99.5th percentile shown)")
    grid(ax, "y")
    return save(fig, path)


def clusters(xy, labels, names, path, title, subtitle):
    import textwrap as _tw
    fig, ax = new(title, subtitle, right=0.72)
    for i, name in enumerate(names):
        m = labels == i
        ax.scatter(xy[m, 0], xy[m, 1], s=7, alpha=0.45, color=SERIES[i % len(SERIES)], linewidths=0,
                   label="\n".join(_tw.wrap(name, 34, break_long_words=False)))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), markerscale=3, fontsize=8.5)
    ax.set_xlabel("component 1 (the direction with the most variation)")
    ax.set_ylabel("component 2")
    grid(ax, "y")
    return save(fig, path)


def world(lon, lat, path, title, subtitle):
    import json as _json
    from matplotlib.collections import PolyCollection
    land = _json.load(open(os.path.join(os.path.dirname(__file__), "land.geojson")))
    polys = []
    for f in land["features"]:
        g = f["geometry"]
        for poly in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            polys.append(np.asarray(poly[0]))
    fig, ax = new(title, subtitle, w=12, h=5.9, right=0.9)
    fig.subplots_adjust(left=0.01, bottom=0.02)
    ax.add_collection(PolyCollection(polys, facecolor="#eef2f6", edgecolor="#cbd5e1", linewidth=0.4))
    hb = ax.hexbin(lon, lat, gridsize=(90, 30), extent=(-180, 180, -60, 85), bins="log", mincnt=1,
                   cmap=LinearSegmentedColormap.from_list("m", ["#f7a3b0", RED, "#8a0015"]), linewidths=0, alpha=0.9)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 85)
    ax.set_aspect("equal")
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    cax = fig.add_axes([0.915, 0.2, 0.012, 0.5])
    cb = fig.colorbar(hb, cax=cax)
    cb.set_label("rows (log)", fontsize=8)
    cb.outline.set_visible(False)
    return save(fig, path)

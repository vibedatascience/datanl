"""A words file written from the data alone, for any CSV without one; the same plain text a person would write,
so it can be read, saved and corrected. What it infers:

  labels     column names split and abbreviations expanded (n_productions -> number of productions)
  synonyms   a thesaurus of words people use for common data concepts (died: death, mortality; sex: gender;
             price: cost; Female: women) matched against each column's name and each label's values
  units      from names (price, usd, pct, age, minutes, km)
  rows       what one row is, from the id column or the file name (production_id -> productions)
  time       a date column, or a year-like column (year, cycle, season, wave)
  bins       cut points for numbers used as groups, at round values near the 20/40/60/80th percentiles
  outcomes   0/1 columns and outcome-like names (died, churn, default, survived), never used to explain each other
  ignore     survey design columns (weights, psu, strata)
  try        example questions, filled from the catalog with this dataset's columns

With an ANTHROPIC_API_KEY in the environment, one model call per dataset adds synonyms, value nicknames and domain
questions to the same file, marked as the model's; questions are still read by the deterministic parser."""
import json
import os
import re
import urllib.request

import numpy as np
import pandas as pd

ABBR = {"n": "number of", "num": "number of", "nb": "number of", "cnt": "count", "pct": "percent", "perc": "percent",
        "avg": "average", "amt": "amount", "qty": "quantity", "chol": "cholesterol", "temp": "temperature",
        "dist": "distance", "dur": "duration", "desc": "description", "dob": "date of birth", "yr": "year", "yrs": "years",
        "dep": "departure", "arr": "arrival", "dest": "destination", "orig": "origin", "tc": "total cholesterol",
        "usd": "USD", "tot": "total", "max": "maximum", "visib": "visibility", "precip": "precipitation", "lat": "latitude",
        "lon": "longitude", "lng": "longitude", "pop": "population", "gdp": "GDP", "rev": "revenue", "cust": "customer",
        "prod": "product", "cat": "category", "addr": "address", "emp": "employee", "dept": "department", "mgr": "manager",
        "sal": "salary", "wt": "weight", "ht": "height", "bmi": "BMI", "hdl": "HDL", "ldl": "LDL", "ai": "AI", "id": "id",
        "pts": "points", "reb": "rebounds", "ast": "assists", "fg": "field goal", "hr": "home runs", "mph": "mph",
        "sqft": "square feet", "km": "km", "kg": "kg", "lbs": "pounds", "hrs": "hours", "mins": "minutes", "secs": "seconds"}

# concept: (words in a column name that point at it, what people call it)
THESAURUS = [
    (r"died|death|dead|deceased|mortality|mortstat", ["died", "death", "deaths", "dying", "die", "dead", "mortality", "death rate", "deceased"]),
    (r"surviv|alive", ["survived", "survival", "survive", "alive", "lived"]),
    (r"^sex$|gender", ["sex", "gender", "men and women"]),
    (r"(^|_)age(_|$)|age_years", ["age", "ages", "how old", "older", "old"]),
    (r"price|cost", ["price", "prices", "cost", "costs", "how much", "expensive", "cheap"]),
    (r"salary|income|wage|earning|pay($|_)", ["salary", "salaries", "pay", "paid", "wage", "wages", "earnings", "earn", "income"]),
    (r"revenue|sales|turnover", ["revenue", "sales", "turnover", "takings"]),
    (r"profit|margin", ["profit", "profits", "margin"]),
    (r"country|nation", ["country", "countries", "nation", "nations"]),
    (r"city|town", ["city", "cities", "town", "towns"]),
    (r"state|province|region", ["state", "states", "region", "regions", "province"]),
    (r"(^|_)year(_|$)|release_year", ["year", "years", "release year", "when"]),
    (r"(^|_)date(_|$)|timestamp|datetime", ["date", "dates", "day", "when", "time"]),
    (r"title|(^|_)name(_|$)", ["title", "name", "names", "titles"]),
    (r"(^|_)kind(_|$)|(^|_)type(_|$)|genre|category|class(_|$)", ["type", "kind", "category", "genre", "sort", "class"]),
    (r"rating|score|stars", ["rating", "ratings", "score", "scores", "stars", "rated"]),
    (r"duration|length|runtime|minutes", ["duration", "length", "runtime", "how long"]),
    (r"distance|miles|(^|_)km(_|$)", ["distance", "how far", "miles", "km"]),
    (r"weight|mass|(^|_)kg(_|$)", ["weight", "how heavy", "mass"]),
    (r"height|tall", ["height", "how tall"]),
    (r"temp", ["temperature", "temp", "heat", "how hot", "how cold"]),
    (r"population|(^|_)pop(_|$)", ["population", "people", "inhabitants", "size"]),
    (r"language|lang(_|$)", ["language", "languages"]),
    (r"company|firm|employer|brand", ["company", "companies", "firm", "brand", "employer"]),
    (r"customer|client", ["customer", "customers", "client", "clients", "buyer"]),
    (r"(^|_)(product|products|item|items|sku)(_|$)", ["product", "products", "item", "items"]),
    (r"employee|staff|worker", ["employee", "employees", "staff", "worker", "workers"]),
    (r"department|dept|team", ["department", "team", "dept"]),
    (r"cause", ["cause", "causes", "reason", "reasons"]),
    (r"churn", ["churn", "churned", "left", "cancelled", "quit"]),
    (r"default", ["default", "defaulted", "defaults"]),
    (r"fraud", ["fraud", "fraudulent", "scam"]),
    (r"(^|_)click", ["click", "clicks", "clicked"]),
    (r"(^|_)conver(t|sion)", ["conversion", "converted", "convert", "conversions"]),
    (r"followup|follow_up|tenure", ["follow up", "follow-up", "tenure", "how long followed"]),
    (r"sitelinks|popularity|views|pageviews|followers|fame", ["fame", "famous", "popularity", "popular", "views", "how well known"]),
    (r"(^|_)origin(_|$)|(^|_)orig(_|$)|departure_airport", ["origin", "origins", "airport", "airports", "departure airport", "leaving from"]),
    (r"(^|_)dest(ination)?(_|$)", ["destination", "destinations", "arrival airport", "going to", "where they fly"]),
    (r"airline|carrier", ["airline", "airlines", "carrier", "carriers"]),
    (r"(^|_)month(_|$)", ["month", "months"]),
    (r"weekday|day_of_week|dow", ["weekday", "weekdays", "day of week", "day of the week"]),
    (r"(^|_)hour(_|$)", ["hour", "hours", "time of day", "hour of day"]),
    (r"latitude|(^|_)lat(_|$)", ["latitude", "lat"]),
    (r"longitude|(^|_)lo?ng?(_|$)", ["longitude", "lon", "lng"]),
]
# what people call common label values
VALUES = [(r"^(f|female|woman|women)$", ["women", "woman", "female", "females", "girls"]),
          (r"^(m|male|man|men)$", ["men", "man", "male", "males", "boys"]),
          (r"^(yes|y|true|t)$", ["yes", "true"]), (r"^(no|n|false)$", ["no", "false"]),
          (r"^tv$", ["tv", "television", "series", "shows", "tv series"]), (r"^film$", ["film", "films", "movie", "movies"]),
          (r"^united states( of america)?$|^usa?$", ["us", "usa", "america", "united states", "the states"]),
          (r"^united kingdom$|^uk$|^gb$", ["uk", "britain", "england", "united kingdom"])]
OUTCOME = r"died|death|dead|mortality|surviv|churn|default|fraud|target|label|outcome|converted|clicked|purchased|readmi|cancel"
DESIGN = r"(survey|sample|samp|design)_?weights?|^wt[a-z0-9]*$|(^|_)psu$|(^|_)strat(a|um)?$|(^|_)sdmv"
UNITS = [(r"usd|dollar|price_usd", "$"), (r"(^|_)(pct|percent|share)(_|$)", "%"), (r"(^|_)age(_|$)", "yrs"),
         (r"minutes|(^|_)mins?(_|$)|delay", "min"), (r"hours|(^|_)hrs?(_|$)", "hours"), (r"(^|_)km(_|$)", "km"),
         (r"miles|distance", "mi"), (r"(^|_)kg(_|$)", "kg"), (r"months", "months"), (r"temp", "deg")]
TIMELIKE = r"(^|_)(year|yr|cycle|season|wave|period|quarter|release_year|vintage|edition)(_|$)"


def plural(w):
    if re.search(r"[^aeiou]y$", w):
        return w[:-1] + "ies"
    return w + ("es" if w.endswith(("x", "ch", "sh")) else "s")


# what one row is also gets called
ROWNOUNS = {"location": ["places", "place", "sites", "spots"], "production": ["titles", "films and series", "movies and shows"],
            "person": ["people", "persons", "participants", "patients"], "participant": ["people", "persons", "participants"],
            "customer": ["customers", "clients", "buyers"], "order": ["orders", "purchases", "sales"],
            "product": ["products", "items"], "movie": ["movies", "films"], "film": ["films", "movies"], "player": ["players"],
            "game": ["games", "matches"], "match": ["matches", "games"], "employee": ["employees", "staff", "workers"],
            "flight": ["flights", "trips"], "transaction": ["transactions", "payments"], "user": ["users", "accounts"],
            "country": ["countries", "nations"], "city": ["cities", "towns"], "song": ["songs", "tracks"], "book": ["books", "titles"]}


def label(c):
    toks = re.findall(r"[a-z]+|\d+", c.lower())
    return " ".join(ABBR.get(t, t) for t in toks).replace("number of of", "number of").strip()


def nice(v):
    if v == 0 or not np.isfinite(v):
        return 0.0
    m = 10 ** np.floor(np.log10(abs(v)))
    for step in (1, 2, 2.5, 5, 10):
        r = round(v / (m * step / 2)) * (m * step / 2)
        if abs(r - v) <= 0.25 * abs(v):
            return float("%.3g" % r)
    return float("%.2g" % v)


def make(S, name):
    """→ the words file text for schema S (roles already inferred)"""
    df, roles = S.df, S.roles
    cols = list(df.columns)
    L = ["# Words for %s (written automatically from the data; edit freely)" % name, ""]
    ids = [c for c in cols if roles.get(c) == "id"]
    rows = None
    for c in ids:
        m = re.match(r"(.+?)_?(id|no|key|code)$", c.lower())
        if m and len(m.group(1)) > 2:
            rows = m.group(1).replace("_", " ")
            break
    base = re.sub(r"[^a-z]+", " ", os.path.splitext(name)[0].lower()).strip()
    if not rows and base.endswith("s") and " " not in base:
        rows = base.rstrip("s")
    plural_ = plural(rows) if rows and not rows.endswith("s") else rows
    L += ["%s rows, %d columns.%s" % (f"{len(df):,}", len(cols), (" One row is one %s." % rows) if rows else ""), ""]
    if rows:
        L += ["## Rows", "", "- %s" % ", ".join(dict.fromkeys([plural_, rows] + ROWNOUNS.get(rows, []) + ["rows", "records"])), ""]
    L += ["## Columns", ""]
    # each thesaurus word goes to one column: a 0/1 column first, then the column the word names exactly, then the shortest name
    owner = {}
    for pat, syn in THESAURUS:
        hit = [c for c in cols if re.search(pat, c.lower()) and roles.get(c) not in ("ignore",) and not re.search(DESIGN, c.lower())]
        if hit:
            ranked = sorted(hit, key=lambda c: (roles.get(c) != "rate", c.lower() not in syn, len(c)))
            best = ranked[0]
            clear = len(hit) == 1 or (roles.get(best) == "rate") != (roles.get(ranked[1]) == "rate") or \
                (best.lower() in syn) != (ranked[1].lower() in syn)
            for w in syn:  # two columns with an equal claim ("salary") keep the word unowned: the question asks which
                owner.setdefault(w, best if clear else None)
    for c in cols:
        if roles.get(c) in ("ignore",) or re.search(DESIGN, c.lower()):
            continue
        lab = label(c)
        words = [lab, c.replace("_", " ")]
        for pat, syn in THESAURUS:
            if re.search(pat, c.lower()):
                words += [w for w in syn if owner.get(w) == c]
        if lab.startswith("number of "):
            words += ["how many " + lab[10:], lab[10:] + " count"]
        unit = next((u for pat, u in UNITS if re.search(pat, c.lower())), "")
        if roles.get(c) == "rate":
            unit = "%"
        # plurals of one-word names: "destination" -> "destinations"
        words += [plural(w) for w in list(words) if len(w.split()[-1]) > 3 and not w.endswith("s") and not w.startswith(("how ", "number of"))]
        seen = []
        for w in words:
            w = re.sub(r"\s+", " ", w.lower()).strip()
            if w and w not in seen:
                seen.append(w)
        L.append("- %s: %s | unit: %s | label: %s" % (c, ", ".join(seen), unit, lab))
    L.append("")
    vals = []
    # the first word of a many-word value stands for it when no other value starts with it ("united" = United Airlines)
    firsts = {}
    for c in cols:
        if roles.get(c) == "category" and df[c].nunique() <= 300:
            for v in df[c].dropna().unique():
                w = str(v).split()
                if len(w) >= 2 and len(w[0]) >= 4 and w[0].isalpha():
                    firsts.setdefault(w[0].lower(), []).append((c, v))
    MONTHS = "january february march april may june july august september october november december".split()
    for c in cols:
        items = []
        if roles.get(c) == "category" and df[c].nunique() <= 300:
            for v in df[c].dropna().unique():
                nick = next((n for pat, n in VALUES if re.match(pat, str(v).strip().lower())), [])
                w = str(v).split()
                if len(w) >= 2 and len(firsts.get(w[0].lower(), [])) == 1 and w[0].lower() not in ("other", "new", "north", "south", "east", "west", "non", "all", "the"):
                    nick = nick + [w[0].lower()]
                if nick:
                    items.append("%s = %s" % (v, ", ".join(nick)))
        elif re.search(r"(^|_)month(_|$)", c.lower()) and pd.api.types.is_numeric_dtype(df[c]) and set(df[c].dropna().unique()) <= set(range(1, 13)):
            items = ["%d = %s, %s" % (i + 1, m, m[:3]) for i, m in enumerate(MONTHS)]
        if items:
            vals.append("- %s: %s" % (c, " | ".join(items)))
    if vals:
        L += ["## Values", ""] + vals + [""]
    timeline = None
    if not S.cols("time"):
        timeline = next((c for c in cols if re.search(TIMELIKE, c.lower()) and pd.api.types.is_numeric_dtype(df[c])
                         and roles.get(c) not in ("id", "ignore") and df[c].nunique() <= 400), None) or \
                   next((c for c in cols if re.search(TIMELIKE, c.lower()) and roles.get(c) == "category"), None)
        if timeline:
            L += ["## Time", "", "- %s" % timeline, ""]
            if roles.get(timeline) == "category":
                L += ["## Order", "", "- %s: %s" % (timeline, ", ".join(sorted(map(str, df[timeline].dropna().unique())))), ""]
    bins = []
    for c in cols:
        if roles.get(c) == "measure" and df[c].nunique() > 12 and c != timeline and not re.search(DESIGN, c.lower()):
            q = df[c].dropna().quantile([0.2, 0.4, 0.6, 0.8]).values
            cuts = sorted({nice(v) for v in q})
            if len(cuts) >= 2:
                bins.append("- %s: %s" % (c, ", ".join("%g" % x for x in cuts)))
    if bins:
        L += ["## Bins", ""] + bins + [""]
    outs = [c for c in cols if roles.get(c) == "rate" or (re.search(OUTCOME, c.lower()) and roles.get(c) not in ("id", "ignore"))]
    if outs:
        L += ["## Outcomes", "", "- " + ", ".join(outs), ""]
    ign = [c for c in cols if re.search(DESIGN, c.lower())]
    if ign:
        L += ["## Ignore", "", "- " + ", ".join(ign), ""]
        L += ["## Caution", "", "- Unweighted: these numbers describe the rows sampled, not the population the survey weights stand for.", ""]
    return "\n".join(L)


def tries(S):
    """example questions for the Try row, from the catalog, favouring an outcome and the timeline"""
    from .catalog import questions
    qs = [q for g, q, e in questions(S)]
    pick = [q for q in qs if q in ("eda", "map", "correlation matrix")]
    order = ("{rate} rate by {cat}", "{rate} by {num}", "what predicts {rate}", "{num} by {cat}", "distribution of {num}",
             "{num} over time", "{cat} by {cat2}", "what correlates with {num}", "top 5 {cat} by {num}", "outliers in {num}")
    from .catalog import USES, slots
    sl = slots(S)
    for tpl in order:
        try:
            q = tpl.format(**sl)
        except KeyError:
            continue
        if q in qs and q not in pick:
            pick.append(q)
    return pick[:10]


def ask_model(S, name, text):
    """one call per dataset: synonyms, value nicknames and domain questions, appended as the model's suggestions"""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return text
    df = S.df
    summary = []
    for c in df.columns:
        ex = ", ".join(str(v)[:30] for v in df[c].dropna().drop_duplicates().head(6))
        summary.append("%s (%s, %d distinct): %s" % (c, S.roles.get(c), df[c].nunique(), ex))
    prompt = ("A table %s has these columns (name, role, distinct values, examples):\n%s\n\n"
              "Reply with JSON only: {\"columns\": {column: [up to 8 words or short phrases people use for it]}, "
              "\"values\": {column: {value: [nicknames]}}, \"questions\": [10 short questions a curious analyst would ask "
              "of this table, in plain words]}. Use only the column names and values shown." % (name, "\n".join(summary)))
    body = json.dumps({"model": os.environ.get("DATANL_MODEL", "claude-haiku-5-5"), "max_tokens": 2000,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, headers={
        "x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    try:
        out = json.load(urllib.request.urlopen(req, timeout=40))["content"][0]["text"]
        got = json.loads(out[out.index("{"):out.rindex("}") + 1])
    except Exception:
        return text
    return merge(text, got, df)


def merge(text, got, df):
    """add the model's words to the deterministic file; only for columns and values that exist"""
    lines = text.splitlines()
    for c, words in (got.get("columns") or {}).items():
        if c not in df.columns:
            continue
        words = [re.sub(r"[^a-z0-9 \-']", "", str(w).lower()).strip() for w in words][:8]
        for i, l in enumerate(lines):
            if l.startswith("- %s: " % c):
                head, _, rest = l.partition(" | ")
                lines[i] = head + "".join(", " + w for w in words if w and w not in head) + " | " + rest
    extra = []
    for c, vals in (got.get("values") or {}).items():
        if c not in df.columns:
            continue
        have = set(map(str, df[c].dropna().unique()))
        items = ["%s = %s" % (v, ", ".join(re.sub(r"[^a-z0-9 \-']", "", str(n).lower()) for n in ns[:6]))
                 for v, ns in vals.items() if str(v) in have and ns]
        if items:
            extra.append("- %s: %s" % (c, " | ".join(items)))
    text = "\n".join(lines)
    if extra:
        text += "\n\n## Values\n\n" + "\n".join(extra) + "\n"
    qs = [re.sub(r"[\r\n]+", " ", str(q)).strip() for q in (got.get("questions") or [])][:10]
    if qs:
        text += "\n## Try (the model's suggestions)\n\n" + "\n".join("- " + q for q in qs) + "\n"
    return text

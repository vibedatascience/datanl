# DataNL

Ask a dataset questions in plain words. A small parser turns each question into a spec, and the spec fills one of
10 vetted analysis recipes. No language model and no generated code: the code shown under each answer is the code that ran.

Built on TermNL's idea (https://github.com/msieur-gab/TermNL): every question ends in act, ask, approve or abstain.

| Outcome | When |
|---|---|
| act | understood, every slot filled |
| ask | a column is ambiguous ("Which delay?"), a slot is missing, or the reading is a guess |
| approve | the recipe would drop rows (a model with missing values) |
| abstain | not about this data, a forecast, an action ("book", "send"), or too few rows match |

## Hosted

Render web service: build `pip install -r requirements.txt`, start `HOST=0.0.0.0 python -m datanl.app` (Render sets PORT).
Datasets: every `data/<name>.csv` with a `data/<name>.words.md`. Now: TidyTuesday 2026-11-17 cholesterol and mortality
(NHANES), and NYC flights 2013 (100k-row sample).

## Any CSV

Upload a CSV or paste a link to one (GitHub page links work) on the page. With no words file, `datanl/autowords.py`
writes one from the data: labels with abbreviations expanded, a thesaurus of what people call common columns and values
(died: death, mortality; sex: gender; Female: women; price: cost), units, a timeline, bins, outcomes, survey-design
columns to ignore, what one row is, and example questions. The page shows the file. With `ANTHROPIC_API_KEY` set,
one model call per dataset adds synonyms, value nicknames and domain questions to that file; questions are still read
by the deterministic parser.

`python3 autotest.py`: the same questions with the hand-written words file and with the automatic one:

| dataset | questions | same reading with the automatic file |
|---|---|---|
| cholesterol_mortality | 44 | 42 (95%) |
| flights | 68 | 64 (94%) |

The rest ask instead of answering; they need world knowledge ("boston" is BOS, "newark" is EWR).

## The 100 generic questions

`datanl/catalog.py` holds 100 questions any table should answer, taken from classic Kaggle EDA notebooks and
ydata-profiling: overview and data quality (30), one number (20), one label (10), two numbers (10), a number by a label
(10), two labels (4), a 0/1 target (5), more than two and time (5), rows (4), clusters (2). They are templates filled
from each dataset's own columns, so `python3 usecases.py` runs all of them on every CSV in `data/`:

| dataset | words file | cases | right |
|---|---|---|---|
| cholesterol_mortality | yes | 100 | 100 |
| flights | yes | 100 | 100 |
| ai_salary_majors | no | 67 | 67 |
| ikea_seating | no | 92 | 92 |

Any CSV dropped in `data/` works without a words file: columns are found by any part of their names, values by
their own text, and a word two columns share ("salary") asks which one.

## Typos

A speller limited to the words the questions and the data use: a weighted edit distance (a neighbouring key or two
swapped letters 0.6, a left-out letter 0.8, a doubled letter 0.5), stretched letters ("countttt"), letters and digits run
together ("top5"), words run together ("surveycycle", "missingvalues"), shorthand ("dist", "freq", "desc"). A real word
is replaced only by a far more common word one slip away ("fist" -> "first", never "heart" -> "heat"); a tie asks.
`python3 typos.py` makes 7 kinds of typo in every use case on every dataset (about 2,200 questions):

| typos | same answer as the clean question | asked | wrong |
|---|---|---|---|
| tuned on (seed 7) | 99% | 16 | 5 |
| unseen (seeds 11, 23) | 99% | 33 | 12 of 4,349 |

## Run

```
pip install pandas numpy scipy statsmodels scikit-learn matplotlib nycflights13
python3 prep_data.py       # data/flights.csv
python3 demo.py            # out/demo.html: a 21-turn session on 336,776 NYC flights
python3 heldout.py         # 40 phrasings, scored
python3 heldout.py 2       # 20 more
python3 verify.py          # every number in the demo, recomputed with plain pandas
```

In your own code: `Agent(Schema("my.csv", "my.words.md")).respond("average revenue by region")`.

## Layout

```
datanl/schema.py    the CSV and its words file: column roles (time, measure, rate, ordinal, category)
datanl/parse.py     question -> words, typos, phrases, cues, filters
datanl/agent.py     reading -> spec, the gate (ask / approve / abstain), follow-ups ("now only for JFK")
datanl/recipes.py   describe, summary, breakdown, top, trend, compare, distribution, relationship, heatmap, model
datanl/chart.py     one chart per answer in one house style
data/flights.words.md   what people call each column and value; the only file a new dataset needs
```

## A new dataset

Write `<name>.words.md` beside the CSV: `## Columns` (words, unit, label), `## Ambiguous`, `## Values` (nicknames),
`## Outcomes` (columns never used to explain each other), `## Order`. See `data/flights.words.md`.

## Statistics the recipes fix

Means with a t-based 95% CI and n; groups under 30 rows left out and named; two groups: Welch t-test plus Mann-Whitney
plus Cohen's d; 3+ groups: Kruskal-Wallis with epsilon squared; shares: z-test or chi-square; relationships: Pearson with
a Fisher CI plus Spearman; models: 80/20 split, a baseline to beat, robust (HC3) errors, and a full model report.

# Golden set evaluation

Runs a fixed list of questions through search with each model and writes a folder of scores. Use it to compare models
and to choose each model's minimum score (cutoff) from numbers.

## Golden set file

A CSV, UTF-8, one row per question and language:

```csv
id,type,lang,query,expect_ch
K01,keyword,en,Heredity,10S04
K01,keyword,ne,वंशानुक्रम,10S04
N01,offtopic,en,How do planets cook rice?,
```

| Column | Meaning |
|---|---|
| `id` | question id; the same id in two languages is the same question |
| `type` | `keyword`, `textbook`, `student` or `offtopic` |
| `lang` | `en`, `ne`, ... |
| `query` | the question |
| `expect_ch` | chapter the answer should come from (such as `10S04`); empty for `offtopic` |

## Run it

From the Looma-AI folder, with Qdrant running and the chunks stored:

```bash
env/bin/python -m appai.cli.eval_golden <golden.csv> --models-dir <models folder> --out <results folder>
```

Options: `--models mpnet e5-small` (default: every ready model), `--top-k 10` (results kept per question and kind),
`--url` (Qdrant, default `QDRANT_URL` or `http://localhost:46333`), `--cutoff` (below). Keep results outside the repo.

Each question is searched once with no cutoff, so every cutoff can be scored from the saved scores.

### Testing other cutoffs

`--cutoff MODEL=SCORE` tests a cutoff for every language, `--cutoff MODEL:LANG=SCORE` for one language (the `lang`
column). Repeat it as needed. It changes this run's results only, not search or the profiles:

```bash
env/bin/python -m appai.cli.eval_golden <golden.csv> --models-dir <models folder> --out <results folder> \
  --cutoff e5-small=0.84 --cutoff e5-small:ne=0.82 --cutoff mpnet=0.35
```

The summary and `run.json` list the cutoffs used.

## Output

A new folder per run, `<results folder>/<date>_<time>_<golden set name>/`:

| File | What |
|---|---|
| `summary.md` | read first: rates at each model's default cutoff, by language, kind and question type; score separation; suggested cutoff |
| `per_question.csv` | one row per question and model: pass / fail and the top result |
| `results.csv` | every result kept, with score and chapter match |
| `sweep.csv` | rates at every cutoff from 0.00 to 1.00, per model, kind and language |
| `run.json` | golden set hash, models, Qdrant collections and sizes, code commit |

The CSV files open in Excel (UTF-8 with BOM, so Nepali shows correctly).

## How results are judged

- On-topic question: a result is right when `expect_ch` is in its `ch_id`. A result with no `ch_id` is
  *unlabelled*: not counted right or wrong, and reported on its own (some videos have no chapter yet).
- Off-topic question: passes when nothing scores above the cutoff.
- *Default cutoff* is the model's own (`min_score` in `embedding_profiles.py`), unless `--cutoff` gives one.
- The suggested cutoff has the most *found + rejected*. It is a starting point for a person, not a decision.

## Limits

- Chapter-level only: it checks the chapter, not the exact page or video.
- With one chapter in the index, no result can be from a wrong chapter; *top1 wrong* becomes useful once more chapters
  are indexed.

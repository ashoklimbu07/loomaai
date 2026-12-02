"""Run a golden set of questions through search and write a folder of scores.

What: searches every question of the golden set with each model, in videos, in PDFs and in both together, then writes
summary.md, per_question.csv, results.csv, sweep.csv and run.json to <out>/<date>_<time>_<golden set name>/.
Why: compares the models and their cutoffs on the same questions, with numbers. See docs/golden-eval.md.
How:
    python -m appai.cli.eval_golden <golden.csv> --models-dir <models folder> --out <results folder>
Inputs: the golden set CSV (id, type, lang, query, expect_ch), the models folder, Qdrant with the chunks stored.
Outputs: one new folder of results. Nothing else is changed.
Side effects: reads local files and Qdrant; writes only the new folder. No downloads.
Exit codes: 0 done; 1 a question can't be searched; 2 a setting is wrong or Qdrant can't be reached.
"""

import os

# Set before any model library is imported: a missing model must fail, not be downloaded.
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import csv
import hashlib
import json
import logging
import statistics
import subprocess
import sys
from datetime import datetime, timezone

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from ..common.chunk_index import collection_name
from ..common.chunk_sources import PDF, VIDEO
from ..common.embedding_profiles import PROFILES
from ..common.golden_eval import (ALL, OFFTOPIC, TYPES, Hit, Query, best_cutoff, load_golden, run_queries, score,
                                  sweep)
from ..common.retrieval import RetrievalError, build_retrievers, ready_profiles
from .index_chunks import DEFAULT_URL, TIMEOUT

logger = logging.getLogger(__name__)
KINDS = (VIDEO, PDF)
RATES = ("found", "top1", "top1_unlabelled", "top1_wrong", "top3", "shown_right", "unlabelled", "rejected")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Score search against a golden set of questions.")
    parser.add_argument("golden", help="golden set CSV: id, type, lang, query, expect_ch")
    parser.add_argument("--out", required=True, help="folder for results; a new folder is made inside it per run")
    parser.add_argument("--models-dir", default=os.getenv("SEARCH_MODELS_DIR"),
                        help="folder with one folder per model (default: SEARCH_MODELS_DIR)")
    parser.add_argument("--models", nargs="+", choices=sorted(PROFILES),
                        help="models to score (default: every ready model)")
    parser.add_argument("--top-k", type=int, default=10, help="results kept per question and kind (default 10)")
    parser.add_argument("--url", default=os.getenv("QDRANT_URL") or DEFAULT_URL, help="Qdrant (default: QDRANT_URL)")
    parser.add_argument("--cutoff", action="append", default=[], metavar="MODEL[:LANG]=SCORE",
                        help="cutoff to test instead of the model's own, for this run only; repeat it, such as "
                             "--cutoff e5-small=0.84 --cutoff e5-small:ne=0.82 --cutoff mpnet=0.35")
    args = parser.parse_args(argv)
    try:
        args.cutoffs = parse_cutoffs(args.cutoff)
    except ValueError as error:
        parser.error(str(error))
    if not args.models_dir:
        parser.error("give --models-dir or set SEARCH_MODELS_DIR")
    if args.top_k < 3:
        parser.error("--top-k must be at least 3")
    return args


def parse_cutoffs(values: list[str]) -> dict[tuple[str, str | None], float]:
    """--cutoff values as {(model, lang or None): score}. Raises ValueError naming the bad one."""
    cutoffs = {}
    for value in values:
        key, _, number = value.partition("=")
        model, _, lang = key.partition(":")
        try:
            cut = float(number)
        except ValueError:
            raise ValueError(f"--cutoff {value}: need MODEL[:LANG]=SCORE") from None
        if model not in PROFILES or not -1 <= cut <= 1:
            raise ValueError(f"--cutoff {value}: need a known model ({', '.join(sorted(PROFILES))}) and a score "
                             "from -1 to 1")
        cutoffs[model, lang or None] = cut
    return cutoffs


class Cutoffs:
    """The cutoff of each model and question language: the model's own (embedding_profiles), unless --cutoff gives
    one. Only this run uses them; search and the profiles don't change."""

    def __init__(self, given: dict[tuple[str, str | None], float]):
        self.given = given

    def of(self, model: str, lang: str | None) -> float:
        """The cutoff for a model's questions in lang (None: the model's cutoff for any language)."""
        for key in ((model, lang), (model, None)):
            if key in self.given:
                return self.given[key]
        return PROFILES[model].min_score

    def label(self, model: str, langs: list[str]) -> str:
        """Such as "0.84 (ne 0.82)": the model's cutoff, then the languages that differ from it."""
        base = self.of(model, None)
        others = [f"{lang} {self.of(model, lang):.2f}" for lang in langs if self.of(model, lang) != base]
        return f"{base:.2f}" + (f" ({', '.join(others)})" if others else "")

    def shown(self, hits: list[Hit]) -> list[Hit]:
        """The hits at or above their cutoff. Score them with score(..., SHOW_ALL)."""
        return [hit for hit in hits if hit.score >= self.of(hit.model, hit.query.lang)]


SHOW_ALL = -1.0  # score() cutoff that keeps every hit given to it


def pct(rate: float | None) -> str:
    """A share as a percentage, or a dash when there was nothing to count."""
    return "–" if rate is None else f"{rate * 100:.0f}%"


def fraction(rate: float | None, total: int) -> str:
    """A share as 'count/total (percent)'."""
    return "–" if rate is None else f"{round(rate * total)}/{total} ({pct(rate)})"


def subset(hits: list[Hit], queries: list[Query], model: str, kind: str, lang: str | None = None,
           types: tuple[str, ...] = TYPES) -> tuple[list[Hit], list[Query]]:
    """The hits and questions of one model, kind and language (None: all) and question types."""
    chosen = [query for query in queries if (lang is None or query.lang == lang) and query.type in types]
    keys = {(query.id, query.lang) for query in chosen}
    return [hit for hit in hits if hit.model == model and hit.kind == kind
            and (hit.query.id, hit.query.lang) in keys], chosen


def top_scores(hits: list[Hit], queries: list[Query]) -> list[float]:
    """The best score of each question (questions with no result are left out)."""
    best: dict[tuple[str, str], float] = {}
    for hit in hits:
        key = (hit.query.id, hit.query.lang)
        best[key] = max(best.get(key, -1.0), hit.score)
    return [best[query.id, query.lang] for query in queries if (query.id, query.lang) in best]


def write_csv(path: str, rows: list[dict]) -> None:
    """Writes dict rows; the first row's keys are the header. Excel opens it as UTF-8 (BOM)."""
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def results_rows(hits: list[Hit], cutoffs: Cutoffs) -> list[dict]:
    """results.csv: every result of every question, before any cutoff."""
    return [{"model": hit.model, "kind": hit.kind, "id": hit.query.id, "type": hit.query.type, "lang": hit.query.lang,
             "query": hit.query.query, "rank": hit.rank, "score": f"{hit.score:.4f}",
             "shown_at_default": "yes" if hit.score >= cutoffs.of(hit.model, hit.query.lang) else "no", "match": hit.match,
             "title": hit.title, "ch_id": " ".join(hit.ch_id), "item_id": hit.item_id} for hit in hits]


def per_question_rows(hits: list[Hit], queries: list[Query], models: list[str], cutoffs: Cutoffs) -> list[dict]:
    """per_question.csv: one row per question and model, videos and PDFs together, at the model's default cutoff."""
    rows = []
    for query in queries:
        for model in models:
            ranked = sorted((hit for hit in hits if hit.model == model and hit.kind == ALL and hit.query == query),
                            key=lambda hit: hit.rank)
            shown = cutoffs.shown(ranked)
            top = ranked[0] if ranked else None
            if query.type == OFFTOPIC:
                verdict = "pass (rejected)" if not shown else "fail (shown)"
            elif not shown:
                verdict = "fail (nothing shown)"
            else:
                verdict = {"yes": "pass", "no": "fail (wrong chapter)", "unlabelled": "unknown (no chapter)"}[
                    shown[0].match]
            rows.append({"id": query.id, "type": query.type, "lang": query.lang, "query": query.query,
                         "model": model, "cutoff": cutoffs.of(model, query.lang), "verdict": verdict,
                         "shown": len(shown), "top_score": f"{top.score:.4f}" if top else "",
                         "top_kind": top.kind if top else "", "top_title": top.title if top else "",
                         "top_match": top.match if top else ""})
    return rows


def sweep_rows(hits: list[Hit], queries: list[Query], models: list[str], langs: list[str]) -> list[dict]:
    """sweep.csv: the rates at every cutoff, per model, kind and language ('all' = both)."""
    rows = []
    for model in models:
        for kind in (ALL, *KINDS):
            for lang in (None, *langs):
                for row in sweep(*subset(hits, queries, model, kind, lang)):
                    rows.append({"model": model, "kind": kind, "lang": lang or "all", "cutoff": f"{row['cutoff']:.2f}",
                                 **{rate: "" if row[rate] is None else f"{row[rate]:.4f}" for rate in RATES},
                                 "on_topic": row["on_topic"], "off_topic": row["off_topic"],
                                 "results_shown": row["results_shown"]})
    return rows


def summary(hits: list[Hit], queries: list[Query], models: list[str], langs: list[str], cutoffs: Cutoffs,
            run: dict) -> str:
    """summary.md: the tables a person reads first."""
    lines = [f"# Golden set results: {run['golden']['name']}", "",
             f"Run {run['started']}. {len(queries)} questions ({', '.join(f'{lang} {sum(q.lang == lang for q in queries)}' for lang in langs)}), "
             f"top {run['top_k']} results kept per question. Models and default cutoffs: "
             + ", ".join(f"{model} {cutoffs.label(model, langs)}" for model in models) + ". A language in brackets has "
             "its own cutoff." + (" Cutoffs given with --cutoff, for this test only: "
                                  + ", ".join(sorted(run["cutoff_args"])) + "." if run["cutoff_args"] else ""), "",
             "**How to read it.** *found*: on-topic questions that got at least one result above the cutoff. "
             "*top1 right / unlabelled / wrong*: the first result shown is from the expected chapter / has no "
             "chapter label (some videos), so it can't be judged / is from another chapter. *top3 right*: one of the "
             "first three is from the expected chapter. *rejected*: off-topic questions that got no result. "
             "*all* = videos and PDFs ranked together. A dash: nothing to count.", ""]

    lines += ["## 1. At each model's default cutoff", "",
              "| Model | Lang | Kind | found | top1 right | top1 unlabelled | top1 wrong | top3 right "
              "| rejected (off-topic) |", "|---|---|---|---|---|---|---|---|---|"]
    for model in models:
        for lang in langs:
            for kind in (ALL, *KINDS):
                part = subset(hits, queries, model, kind, lang)
                rates = score(cutoffs.shown(part[0]), part[1], SHOW_ALL)
                on_topic = rates["on_topic"]
                lines.append(f"| {model} | {lang} | {kind} | {fraction(rates['found'], on_topic)} | "
                             f"{fraction(rates['top1'], on_topic)} | {fraction(rates['top1_unlabelled'], on_topic)} | "
                             f"{fraction(rates['top1_wrong'], on_topic)} | {fraction(rates['top3'], on_topic)} | "
                             f"{fraction(rates['rejected'], rates['off_topic'])} |")

    lines += ["", "## 2. By question type (videos and PDFs together, default cutoff)", "",
              "| Model | Lang | Type | found / rejected | top1 right | top1 unlabelled | top1 wrong | top3 right |",
              "|---|---|---|---|---|---|---|---|"]
    for model in models:
        for lang in langs:
            for kind_of in TYPES:
                hit_part, query_part = subset(hits, queries, model, ALL, lang, (kind_of,))
                rates = score(cutoffs.shown(hit_part), query_part, SHOW_ALL)
                if kind_of == OFFTOPIC:
                    lines.append(f"| {model} | {lang} | {kind_of} | {fraction(rates['rejected'], rates['off_topic'])}"
                                 " rejected | – | – | – | – |")
                else:
                    lines.append(f"| {model} | {lang} | {kind_of} | {fraction(rates['found'], rates['on_topic'])} "
                                 f"found | {fraction(rates['top1'], rates['on_topic'])} | "
                                 f"{fraction(rates['top1_unlabelled'], rates['on_topic'])} | "
                                 f"{fraction(rates['top1_wrong'], rates['on_topic'])} | "
                                 f"{fraction(rates['top3'], rates['on_topic'])} |")

    lines += ["", "## 3. Do the scores separate real questions from nonsense?", "",
              "Best score of each question (videos and PDFs together). A cutoff works cleanly only when the lowest "
              "on-topic score is above the highest off-topic score.", "",
              "| Model | Lang | on-topic lowest | on-topic median | off-topic median | off-topic highest | clean gap? |",
              "|---|---|---|---|---|---|---|"]
    for model in models:
        for lang in langs:
            hit_part, query_part = subset(hits, queries, model, ALL, lang)
            on = top_scores(hit_part, [query for query in query_part if query.type != OFFTOPIC])
            off = top_scores(hit_part, [query for query in query_part if query.type == OFFTOPIC])
            if not on or not off:
                continue
            gap = "yes" if min(on) > max(off) else f"no (overlap {max(off) - min(on):.3f})"
            lines.append(f"| {model} | {lang} | {min(on):.3f} | {statistics.median(on):.3f} | "
                         f"{statistics.median(off):.3f} | {max(off):.3f} | {gap} |")

    lines += ["", "## 4. Suggested cutoff", "",
              "The cutoff with the most *found + rejected* (videos and PDFs together). Tied cutoffs are shown as a "
              "range. This is a starting point for a person to choose, not a decision; see sweep.csv for every cutoff.",
              "", "| Model | Lang | default | found / rejected at default | best range | found / rejected at best |",
              "|---|---|---|---|---|---|"]
    for model in models:
        for lang in (None, *langs):
            part = subset(hits, queries, model, ALL, lang)
            rows = sweep(*part)
            best = best_cutoff(rows)
            if best is None:
                continue
            low, high, _ = best
            now, at_best = score(cutoffs.shown(part[0]), part[1], SHOW_ALL), score(*part, low)
            label = cutoffs.label(model, langs) if lang is None else f"{cutoffs.of(model, lang):.2f}"
            lines.append(f"| {model} | {lang or 'all'} | {label} | {pct(now['found'])} / "
                         f"{pct(now['rejected'])} | {low:.2f}–{high:.2f} | {pct(at_best['found'])} / "
                         f"{pct(at_best['rejected'])} |")

    lines += ["", "## Files", "",
              "- `per_question.csv`: one row per question and model, with pass / fail and the top result.",
              "- `results.csv`: every result kept, with its score and chapter match.",
              "- `sweep.csv`: the rates at every cutoff from 0.00 to 1.00, per model, kind and language.",
              "- `run.json`: what was used: golden set hash, models, Qdrant collections, code commit.", ""]
    return "\n".join(lines)


def code_commit() -> str:
    """The commit of this code, with -dirty when it has uncommitted changes; 'unknown' outside git."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], cwd=here, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True).stdout
        return commit + ("-dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(args: argparse.Namespace) -> int:
    """Searches, scores and writes the folder; returns the exit code."""
    queries = load_golden(args.golden)
    client = QdrantClient(url=args.url, timeout=TIMEOUT)
    ready = [profile.name for profile in ready_profiles(client, args.models_dir, KINDS)]
    models = args.models or ready
    not_ready = [model for model in models if model not in ready]
    if not_ready or not models:
        raise ValueError(f"not ready: {', '.join(not_ready) or 'no model'}; each needs its files in "
                         f"{args.models_dir}/<model> and its chunks in Qdrant")
    langs = sorted({query.lang for query in queries})
    cutoffs = Cutoffs(args.cutoffs)
    started = datetime.now(timezone.utc).astimezone()
    with open(args.golden, "rb") as file:
        golden_sha = hashlib.sha256(file.read()).hexdigest()
    name = os.path.splitext(os.path.basename(args.golden))[0]
    out = os.path.join(args.out, f"{started:%Y-%m-%d_%H%M%S}_{name}")
    os.makedirs(out)  # a new folder each run: never overwrite earlier results

    hits = []
    collections = {}
    for model in models:
        logger.warning("searching %d questions with %s", len(queries), model)
        retrievers = build_retrievers(client, KINDS, PROFILES[model], os.path.join(args.models_dir, model),
                                      chunks_per_item=1)
        stored = {collection.name for collection in client.get_collections().collections}
        retrievers = {kind: retriever for kind, retriever in retrievers.items()
                      if collection_name(kind, PROFILES[model]) in stored}
        for kind in retrievers:
            name_in_qdrant = collection_name(kind, PROFILES[model])
            collections[name_in_qdrant] = client.get_collection(name_in_qdrant).points_count
        hits += run_queries(model, retrievers, queries, args.top_k)

    run_info = {"started": started.isoformat(timespec="seconds"), "code_commit": code_commit(), "top_k": args.top_k,
                "golden": {"name": name, "file": os.path.abspath(args.golden), "sha256": golden_sha,
                           "questions": len(queries)},
                "models": {model: {"repo": PROFILES[model].repo, "revision": PROFILES[model].revision,
                                   "profile_cutoff": PROFILES[model].min_score,
                                   "cutoff_by_lang": {lang: cutoffs.of(model, lang) for lang in langs}} for model in models},
                "qdrant": {"url": args.url, "collections": collections}, "cutoff_args": args.cutoff}
    write_csv(os.path.join(out, "results.csv"), results_rows(hits, cutoffs))
    write_csv(os.path.join(out, "per_question.csv"), per_question_rows(hits, queries, models, cutoffs))
    write_csv(os.path.join(out, "sweep.csv"), sweep_rows(hits, queries, models, langs))
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as file:
        json.dump(run_info, file, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as file:
        file.write(summary(hits, queries, models, langs, cutoffs, run_info))
    print(out)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    try:
        return run(args)
    except RetrievalError as error:
        logger.error("%s", error)
        return 1
    except (ValueError, OSError, ImportError, ApiException) as error:
        logger.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())

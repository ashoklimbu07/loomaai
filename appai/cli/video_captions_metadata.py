"""Step 3: add Looma video metadata to clean caption text -> dataset.jsonl (one line per video).

Usage (from the Looma-AI root):
    env/bin/python -m appai.cli.video_captions_metadata <folder>                  # writes <folder>/dataset.jsonl
    env/bin/python -m appai.cli.video_captions_metadata <folder> --out my.jsonl   # choose the output file

Reads only <name>.clean.txt files (run clean_video_captions_text first).
Uses MONGO_URI / MONGO_DB, default mongodb://localhost:47017 / looma (same as the Makefile).
"""
import argparse
import os
from pathlib import Path

from pymongo import MongoClient

from ..common.video_captions_metadata import build_record, find_clean_files, find_looma_video, video_name, write_jsonl

parser = argparse.ArgumentParser(description="Video captions metadata tool")
parser.add_argument("path", type=Path, help="a folder of .clean.txt files (or one .clean.txt file)")
parser.add_argument("--out", type=Path, help="output .jsonl file (default: <folder>/dataset.jsonl)")
args = parser.parse_args()

if not args.path.exists():
    parser.error(f"not found: {args.path}")
root = args.path if args.path.is_dir() else args.path.parent
out_file = args.out or root / "dataset.jsonl"

client = MongoClient(os.getenv("MONGO_URI", "mongodb://localhost:47017"), serverSelectionTimeoutMS=5000)
activities = client.get_database(os.getenv("MONGO_DB", "looma")).get_collection("activities")

files = find_clean_files(args.path)
records = []
for clean_file in files:
    doc, matches = find_looma_video(activities, video_name(clean_file))
    if doc is None:
        print(f"WARNING no Looma video found, metadata left empty: {clean_file}")
    elif matches > 1:
        print(f"WARNING {matches} Looma videos match, using the first one: {clean_file}")
    record = build_record(clean_file, root, doc)
    records.append(record)
    print(f"{record['word_count']:>6} words  {record['fn'] or '-':<40} {record['title'] or '-'}")

write_jsonl(records, out_file)
print(f"\nWrote {len(records)} video record(s) to {out_file}")

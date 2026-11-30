"""Clean video caption text files (.txt made from .srt/.vtt captions).

Usage (from the Looma-AI root):
    python3 -m appai.cli.clean_video_captions_text <file.txt>          # clean one file
    python3 -m appai.cli.clean_video_captions_text <folder>            # clean every .txt in the folder and its subfolders
    python3 -m appai.cli.clean_video_captions_text <path> --inplace    # overwrite the original instead of writing <name>.clean.txt
    python3 -m appai.cli.clean_video_captions_text <path> --keep-lines # keep caption line breaks instead of one sentence per line
"""
import argparse
from pathlib import Path

from ..common.clean_video_captions_text import clean_file, find_txt_files

parser = argparse.ArgumentParser(description="Video caption text cleaning tool")
parser.add_argument("path", type=Path, help="a .txt file or a folder of .txt files")
parser.add_argument("--inplace", action="store_true", help="overwrite the original file")
parser.add_argument("--keep-lines", action="store_true", help="keep original caption lines (no sentence joining)")
args = parser.parse_args()

if not args.path.exists():
    parser.error(f"not found: {args.path}")

files = find_txt_files(args.path)
for src in files:
    before = len(src.read_text(encoding="utf-8", errors="replace").split())
    dst = clean_file(src, inplace=args.inplace, sentences=not args.keep_lines)
    after = len(dst.read_text(encoding="utf-8").split())
    print(f"{before:>6} -> {after:>6} words  {dst}")
print(f"\nCleaned {len(files)} file(s).")

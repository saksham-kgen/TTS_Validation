"""
Download audio files from Google Drive links in a CSV and run quality analysis.

CSV format expected:
    Language, Session ID, Audio Link
    (Audio Link column must contain Google Drive share URLs)

Usage:
    python run_from_csv.py path/to/sheet.csv
    python run_from_csv.py path/to/sheet.csv --output results.csv
    python run_from_csv.py path/to/sheet.csv --keep-audio   # don't delete downloaded files
"""

import os
import re
import sys
import shutil
import argparse

import pandas as pd
import gdown
from tqdm import tqdm

from smart_evaluate import process_file_smart

DOWNLOAD_DIR = "downloaded_audio"
OUTPUT_REPORT = "analysis_report.csv"


def extract_drive_id(url: str) -> str | None:
    """Pull the file ID out of any common Google Drive share URL format."""
    match = re.search(r'/file/d/([a-zA-Z0-9_-]+)', url)
    if match:
        return match.group(1)
    match = re.search(r'[?&]id=([a-zA-Z0-9_-]+)', url)
    if match:
        return match.group(1)
    return None


def download_drive_file(file_id: str, dest_path: str) -> bool:
    """Download a Google Drive file to dest_path. Returns True on success."""
    url = f"https://drive.google.com/uc?id={file_id}&export=download"
    try:
        result = gdown.download(url, dest_path, quiet=False, fuzzy=True)
        return result is not None and os.path.exists(dest_path)
    except Exception as e:
        print(f"  Download failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Run TTS analysis from a CSV of Google Drive links")
    parser.add_argument("csv_path", help="Path to the CSV file with audio links in column C")
    parser.add_argument("--output", default=OUTPUT_REPORT, help="Output CSV report path")
    parser.add_argument("--keep-audio", action="store_true", help="Keep downloaded audio files after analysis")
    parser.add_argument("--full", action="store_true", help="Force full-file analysis (disable smart chunking)")
    args = parser.parse_args()

    if not os.path.exists(args.csv_path):
        print(f"Error: CSV not found at {args.csv_path}")
        sys.exit(1)

    df_input = pd.read_csv(args.csv_path)

    # Normalise column names — strip whitespace
    df_input.columns = [c.strip() for c in df_input.columns]

    required = {"Language", "Session ID", "Audio Link"}
    missing = required - set(df_input.columns)
    if missing:
        print(f"Error: CSV is missing columns: {missing}")
        print(f"Found columns: {list(df_input.columns)}")
        sys.exit(1)

    os.makedirs(DOWNLOAD_DIR, exist_ok=True)

    all_rows = []

    for _, entry in tqdm(df_input.iterrows(), total=len(df_input), desc="Files"):
        language   = str(entry["Language"]).strip()
        session_id = str(entry["Session ID"]).strip()
        drive_url  = str(entry["Audio Link"]).strip()

        print(f"\n--- {language} | {session_id} ---")
        print(f"URL: {drive_url}")

        file_id = extract_drive_id(drive_url)
        if not file_id:
            print("  Could not extract Drive file ID — skipping.")
            continue

        # Use session_id as filename so each file has a unique, traceable name
        dest_path = os.path.join(DOWNLOAD_DIR, f"{session_id}.wav")

        if os.path.exists(dest_path):
            print(f"  Already downloaded: {dest_path}")
        else:
            print(f"  Downloading to {dest_path}...")
            ok = download_drive_file(file_id, dest_path)
            if not ok:
                print("  Download failed — skipping.")
                continue

        extra_meta = {"Language": language, "Session ID": session_id}
        file_rows = process_file_smart(dest_path, force_full=args.full, extra_meta=extra_meta)
        all_rows.extend(file_rows)

    if not all_rows:
        print("\nNo results generated.")
        return

    df_out = pd.DataFrame(all_rows)

    # Column order: metadata first, then standard analysis columns
    chunk_score_cols = sorted(c for c in df_out.columns if c.startswith("Chunk_") and c.endswith("_Score"))
    cols = [
        "Language", "Session ID", "Filename",
        "Metric", "Description", "Threshold",
        *chunk_score_cols,
        "Max_Score", "PASS OR FAIL",
    ]
    existing = [c for c in cols if c in df_out.columns]
    df_out = df_out[existing]

    df_out.to_csv(args.output, index=False)
    print(f"\nReport saved to: {args.output}")

    if not args.keep_audio:
        shutil.rmtree(DOWNLOAD_DIR, ignore_errors=True)
        print(f"Cleaned up downloaded audio from: {DOWNLOAD_DIR}")
    else:
        print(f"Downloaded audio kept in: {DOWNLOAD_DIR}")


if __name__ == "__main__":
    main()

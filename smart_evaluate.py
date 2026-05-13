import os
import argparse
import pandas as pd
import librosa
import soundfile as sf
import numpy as np
import traceback
from tqdm import tqdm
from evaluate import evaluate_file

import config
THRESHOLDS = config.THRESHOLDS

NUM_CHUNKS = 5
CHUNK_DURATION = 30.0

METRIC_DESCRIPTIONS = {
    'SRMR': 'Technical measurement of reverberation and room acoustics',
    'SIGMOS_DISC': 'Audio continuity and smoothness',
    'VQScore': 'Overall voice quality assessment',
    'WVMOS': 'Predicted subjective quality rating',
    'SIGMOS_OVRL': 'Comprehensive overall audio quality',
    'SIGMOS_REVERB': 'Perceived reverberation quality'
}


def _extract_chunks(input_path, duration_sec):
    """Extract NUM_CHUNKS evenly-spaced 30s chunks from a large file.
    Returns list of (chunk_index, chunk_path) tuples."""
    chunks_dir = os.path.join(os.path.dirname(input_path), "temp_smart_chunks")
    os.makedirs(chunks_dir, exist_ok=True)

    segment_length = duration_sec / NUM_CHUNKS
    chunk_paths = []

    for i in range(NUM_CHUNKS):
        segment_center = (i * segment_length) + (segment_length / 2)
        start_time = max(0, segment_center - (CHUNK_DURATION / 2))
        if start_time + CHUNK_DURATION > duration_sec:
            start_time = max(0, duration_sec - CHUNK_DURATION)

        try:
            y_chunk, sr_chunk = librosa.load(input_path, sr=None, offset=start_time, duration=CHUNK_DURATION)
            chunk_filename = f"{os.path.basename(input_path)}_chunk_{i}.wav"
            chunk_path = os.path.join(chunks_dir, chunk_filename)
            sf.write(chunk_path, y_chunk, sr_chunk)
            chunk_paths.append((i, chunk_path))
        except Exception as e:
            print(f"Error extracting chunk {i}: {e}")
            chunk_paths.append((i, None))

    return chunk_paths


def _evaluate_chunks(chunk_paths):
    """Run evaluate_file on each chunk path.
    Returns dict: metric -> list of (chunk_index, score_or_None)."""
    # Pre-fill with None for all expected chunk indices
    all_indices = [i for i, _ in chunk_paths]
    per_chunk = {metric: {i: None for i in all_indices} for metric in THRESHOLDS.keys()}

    for chunk_idx, chunk_path in chunk_paths:
        if chunk_path is None:
            continue
        try:
            rows = evaluate_file(chunk_path)
            for row in rows:
                metric = row['Metric']
                score = row['Score']
                if metric in per_chunk:
                    per_chunk[metric][chunk_idx] = score
        except Exception as e:
            print(f"Error evaluating chunk {chunk_idx} ({chunk_path}): {e}")

    return per_chunk


def process_file_smart(input_path, force_full=False, extra_meta=None):
    """Evaluate an audio file and return a list of per-metric result rows.

    extra_meta: optional dict of columns to prepend to every row (e.g. Language, Session ID).
    """
    print(f"Processing {input_path}...")

    try:
        info = sf.info(input_path)
        duration_sec = info.duration
        print(f"Total Duration: {duration_sec/60:.2f} mins")

        if force_full:
            print("Force Full: Analyzing full duration...")
            chunk_paths = [(0, input_path)]
        elif duration_sec > 180:
            print(f"Large file. Using Smart Sampling ({NUM_CHUNKS} chunks of {CHUNK_DURATION}s)...")
            chunk_paths = _extract_chunks(input_path, duration_sec)
            if not any(p for _, p in chunk_paths):
                print("Warning: All chunk extractions failed, falling back to full file.")
                chunk_paths = [(0, input_path)]
        else:
            print("Short file. Analyzing full duration...")
            chunk_paths = [(0, input_path)]

        per_chunk = _evaluate_chunks(chunk_paths)

        file_rows = []
        filename = os.path.basename(input_path)
        chunk_indices = [i for i, _ in chunk_paths]

        for metric, scores_by_chunk in per_chunk.items():
            threshold = THRESHOLDS[metric]

            # Build individual chunk score columns (Chunk_1 … Chunk_5)
            chunk_cols = {}
            valid_scores = []
            for rank, chunk_idx in enumerate(chunk_indices, start=1):
                score = scores_by_chunk.get(chunk_idx)
                chunk_cols[f'Chunk_{rank}_Score'] = score
                if score is not None:
                    valid_scores.append(score)

            if not valid_scores:
                continue

            max_score = max(valid_scores)
            status = 'PASS' if max_score >= threshold else 'FAIL'

            row = {
                **(extra_meta or {}),
                'Filename': filename,
                'Metric': metric,
                'Description': METRIC_DESCRIPTIONS.get(metric, ''),
                'Threshold': threshold,
                **chunk_cols,
                'Max_Score': max_score,
                'PASS OR FAIL': status,
            }
            file_rows.append(row)

        return file_rows

    except Exception as e:
        print(f"Failed to process file {input_path}: {e}")
        traceback.print_exc()
        return []


def main():
    parser = argparse.ArgumentParser(description='Smart Audio Evaluation — per-chunk scores + max')
    parser.add_argument('input_path', help='Path to audio file or directory')
    parser.add_argument('--output', default='smart_avg_report.csv', help='Output CSV file')
    parser.add_argument('--full', action='store_true', help='Force full-file analysis (disable sampling)')

    args = parser.parse_args()
    input_path = args.input_path

    files = []
    if os.path.isdir(input_path):
        for root, dirs, filenames in os.walk(input_path):
            if 'temp_smart_chunks' in root:
                continue
            for filename in filenames:
                if filename.lower().endswith(('.wav', '.mp3', '.flac')):
                    files.append(os.path.join(root, filename))
    elif os.path.isfile(input_path):
        files.append(input_path)
    else:
        print(f"Error: Invalid path {input_path}")
        return

    print(f"Found {len(files)} files to evaluate.")

    all_rows = []
    for file_path in tqdm(files):
        file_rows = process_file_smart(file_path, force_full=args.full)
        all_rows.extend(file_rows)

    df = pd.DataFrame(all_rows)

    # Build column order: fixed prefix, dynamic Chunk_N cols, fixed suffix
    chunk_score_cols = [c for c in df.columns if c.startswith('Chunk_') and c.endswith('_Score')]
    chunk_score_cols.sort()
    cols = ['Filename', 'Metric', 'Description', 'Threshold', *chunk_score_cols, 'Max_Score', 'PASS OR FAIL']
    existing_cols = [c for c in cols if c in df.columns]
    df = df[existing_cols] if not df.empty else pd.DataFrame(columns=cols)

    df.to_csv(args.output, index=False)
    print(f"Report saved to {args.output}")


if __name__ == '__main__':
    main()

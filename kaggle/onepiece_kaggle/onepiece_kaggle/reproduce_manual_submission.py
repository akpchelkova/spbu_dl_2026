"""Reproduce the V4 CSV from automatic V2 predictions and manual overrides.

This utility does NOT train or run a model. It applies human-reviewed labels
and keeps the same test IDs and order as the automatic submission.

Example: python reproduce_manual_submission.py
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent

def read_labels(path: Path, label: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"id":"string"})
    if list(frame.columns) != ["id", "label"]:
        raise ValueError(f"{label}: expected exactly the id,label columns")
    if frame.id.isna().any() or frame.id.duplicated().any():
        raise ValueError(f"{label}: null or duplicated ID")
    frame["label"] = pd.to_numeric(frame["label"], errors="raise")
    if frame.label.isna().any() or (frame.label % 1 != 0).any() or not frame.label.between(0, 17).all():
        raise ValueError(f"{label}: invalid labels; expected integers from 0 to 17")
    frame["label"] = frame.label.astype(int)
    return frame

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=Path, default=HERE/'results'/'submission_v2_automatic.csv')
    ap.add_argument('--overrides', type=Path, default=HERE/'results'/'confirmed_overrides.csv')
    ap.add_argument('--output', type=Path, default=HERE/'outputs'/'submission_recreated.csv')
    ap.add_argument('--expected', type=Path, default=HERE/'results'/'submission_v4_manual.csv')
    args = ap.parse_args()

    base = read_labels(args.base, 'V2')
    changes = read_labels(args.overrides, 'manual')
    if len(base) != 849:
        raise ValueError(f'Expected 849 test IDs, got {len(base)}')
    if not set(changes.id).issubset(set(base.id)):
        raise ValueError('Manual overrides contain unknown test IDs')
    mapping = changes.set_index('id')['label']
    result = base.copy()
    result['label'] = result.id.map(mapping).fillna(result.label).astype(int)
    actually_changed = (result.label != base.label).sum()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f'V2 predictions: {len(base)}; reviewed: {len(changes)}; actual changes: {actually_changed}')
    print(f'CSV saved: {args.output}')
    if args.expected.exists():
        target = read_labels(args.expected, 'expected V4')
        if not result.equals(target):
            raise AssertionError('Recreated V4 differs from the saved V4 final file')
        print('CHECK OK: exact match with archived V4 submission')

if __name__ == '__main__':
    main()

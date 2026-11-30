"""Codabench submission file writers.

The TidyLang 2026 challenge expects a zip archive at its root containing
exactly two files (see ``eval_data/README.md`` shipped with the official
evaluation data):

- ``tl26_lid.txt``: one predicted language code per line, same order as the
  provided ``tl26_lid.txt`` input file list.
- ``tl26_pairs.txt``: one predicted similarity/log-likelihood-ratio score per
  line, same order as the provided ``tl26_pairs.txt`` input pair list.
"""
from __future__ import annotations

import os
import zipfile


def write_lid_predictions(predictions: list[str], output_path: str):
    with open(output_path, "w") as f:
        for lang in predictions:
            f.write(f"{lang}\n")


def write_pair_scores(scores: list[float], output_path: str):
    with open(output_path, "w") as f:
        for score in scores:
            f.write(f"{score:.6f}\n")


def package_submission(lid_file: str, pairs_file: str, zip_path: str):
    """Zips the two prediction files at the archive root, as required by
    Codabench (no subfolders, no extra files).
    """
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(lid_file, arcname=os.path.basename(lid_file))
        zf.write(pairs_file, arcname=os.path.basename(pairs_file))

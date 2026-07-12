#!/usr/bin/env python3
"""Reproduce the exploratory analysis.

Prints the dataset summary, the covariance-rank table (the core problem), the
linear-probe scores, and the accent-similarity matrix.

    python scripts/run_eda.py --data-root data
"""

from __future__ import annotations

import argparse
from pathlib import Path

from accent_clf.config import Config
from accent_clf.data import load_bundle
from accent_clf.eda import accent_similarity, linear_probe
from accent_clf.features import GenderProjector
from accent_clf.models.shrinkage import covariance_ranks


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--skip-probe", action="store_true", help="the probe is slow")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config()
    cfg.paths.root = args.data_root
    cfg.paths.__post_init__()

    emb = cfg.paths.embeddings
    standard = load_bundle(emb / "standard.pkl")
    archive = load_bundle(emb / "archive.pkl")
    personalized = load_bundle(emb / "personalized.pkl")

    print("=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    for name, bundle in [
        ("archive (accents)", archive),
        ("personalized (test)", personalized),
    ]:
        print(f"\n--- {name} ---")
        print(bundle.summary())
    print(f"\nstandard windows (prior source): {len(standard)}")

    print("\n" + "=" * 60)
    print("THE PROBLEM: SINGULAR CLASS COVARIANCES")
    print("=" * 60)
    ranks = covariance_ranks(archive.X, archive.accent)
    print(ranks.to_string(index=False))
    print("\nEvery accent covariance has rank <= N-1 < 768, so it cannot be")
    print("inverted. Only the standard set is close to full rank -- which is")
    print("exactly why it can serve as the prior.")

    print("\n" + "=" * 60)
    print("GENDER REMOVAL")
    print("=" * 60)
    projector = GenderProjector().fit(standard)
    archive_clean = projector.transform(archive)
    print(f"gender axis fitted on {len(standard)} standard windows")
    print("projected out of every dataset (same direction -> no leakage)")

    if not args.skip_probe:
        print("\n" + "=" * 60)
        print("LINEAR PROBE (before / after gender removal)")
        print("=" * 60)
        print("\nbefore:")
        print(linear_probe(archive).round(3).to_string())
        print("\nafter:")
        print(linear_probe(archive_clean).round(3).to_string())
        print("\nHigh accent + low speaker is what we want: the model learns")
        print("accent, not individual voices.")

    print("\n" + "=" * 60)
    print("ACCENT SIMILARITY (which pairs will be confused?)")
    print("=" * 60)
    print(accent_similarity(archive_clean).round(3).to_string())
    print("\nItalian and Persian sit close together -- expect that confusion.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fit the final model (Bayesian covariance shrinkage) and save it.

    python scripts/train.py --data-root data --nu 1200 --pca 300
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from accent_clf.config import Config
from accent_clf.evaluation import speaker_level_scores
from accent_clf.models.shrinkage import BayesianShrinkageClassifier
from accent_clf.pipeline import AccentPipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--pca", type=int, default=300, help="PCA components")
    p.add_argument("--nu", type=float, default=1200.0, help="prior strength")
    p.add_argument("--k-support", type=int, default=20, help="support speakers")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cfg = Config()
    cfg.paths.root = args.data_root
    cfg.paths.__post_init__()
    cfg.paths.mkdirs()
    cfg.model.pca_components = args.pca
    cfg.model.nu = args.nu
    cfg.split.k_support = args.k_support

    pipeline = AccentPipeline(cfg).prepare()
    print(f"PCA: {args.pca} components, "
          f"{pipeline.pca.explained_variance:.1%} variance retained")

    draw = pipeline.draw(seed=args.seed)
    print(f"support: {len(draw.X_support)} windows from K={args.k_support} "
          f"speakers per accent")

    model = BayesianShrinkageClassifier(
        sigma_prior=pipeline.sigma_prior, nu=cfg.model.nu, eps=cfg.model.eps
    ).fit(draw.X_support, draw.y_support)

    print("\nshrinkage weight lambda per class (1.0 = fully prior):")
    print(model.shrinkage_weights().round(3).to_string())

    accuracy, macro_f1, agg = speaker_level_scores(
        model, draw.X_test, draw.y_test, draw.spk_test
    )
    print(f"\nheld-out speaker accuracy: {accuracy:.3f} | macro-F1: {macro_f1:.3f}")

    out = args.out or cfg.paths.artifacts / "shrinkage_model.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        pickle.dump({"model": model, "pca": pipeline.pca, "config": cfg}, fh)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()

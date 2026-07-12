"""Speaker-level evaluation.

Every metric in this project is computed **per speaker, not per window**. A
speaker contributes many overlapping windows; we average their posteriors into a
single decision before scoring. Both models are evaluated identically, so their
numbers are directly comparable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score


def aggregate_to_speaker(
    posteriors: np.ndarray,
    classes: np.ndarray,
    speaker: np.ndarray,
    y_true: np.ndarray,
) -> pd.DataFrame:
    """Average window posteriors into one prediction per speaker."""
    df = pd.DataFrame(posteriors, columns=classes)
    df["speaker"] = speaker
    df["true"] = y_true

    agg = df.groupby("speaker").agg(
        {**{c: "mean" for c in classes}, "true": "first"}
    )
    agg["pred"] = agg[list(classes)].idxmax(axis=1)
    return agg


def speaker_level_scores(
    model,
    X: np.ndarray,
    y_true: np.ndarray,
    speaker: np.ndarray,
) -> tuple[float, float, pd.DataFrame]:
    """Return ``(accuracy, macro_f1, per_speaker_table)``."""
    posteriors = model.predict_proba(X)
    agg = aggregate_to_speaker(posteriors, model.classes_, speaker, y_true)

    accuracy = float((agg["pred"] == agg["true"]).mean())
    macro_f1 = float(f1_score(agg["true"], agg["pred"], average="macro"))
    return accuracy, macro_f1, agg


def confusion(agg: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Speaker-level confusion matrix as a labelled frame."""
    cm = confusion_matrix(agg["true"], agg["pred"], labels=classes)
    return pd.DataFrame(cm, index=classes, columns=classes)


def per_class_report(agg: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Precision / recall / F1 per accent."""
    rep = classification_report(
        agg["true"],
        agg["pred"],
        labels=classes,
        output_dict=True,
        zero_division=0,
    )
    return pd.DataFrame(rep).T


def multi_seed_evaluation(
    fit_predict_fn,
    n_seeds: int = 5,
) -> pd.DataFrame:
    """Run one draw per seed and collect the scores.

    ``fit_predict_fn(seed) -> (accuracy, macro_f1)``.

    Single-seed numbers were what misled us on the ensemble, so every headline
    result in the report is a mean over several seeds with its spread.
    """
    rows = []
    for seed in range(n_seeds):
        accuracy, macro_f1 = fit_predict_fn(seed)
        rows.append({"seed": seed, "accuracy": accuracy, "macro_f1": macro_f1})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, name: str) -> str:
    """Format a multi-seed table as one reportable line."""
    return (
        f"{name}: accuracy {df.accuracy.mean():.3f} +/- {df.accuracy.std():.3f} | "
        f"macro-F1 {df.macro_f1.mean():.3f}"
    )

"""Exploratory analysis: the checks that shaped the modelling.

Three diagnostics, each of which changed a downstream decision.

1. **UMAP.** Showed the accents do *not* separate cleanly, and that the points
   split mainly by gender -- even within one accent. This is what motivated the
   gender-removal step.
2. **Linear probe.** Quantified how much of each factor the embeddings carry:
   accent 0.865, gender 0.34, speaker 0.0. Reassuring -- accent is highly
   recoverable while speaker identity is essentially not, so the model is
   learning accent rather than memorising individuals.
3. **Cosine similarity of class means.** Predicted, before any modelling, which
   accents would be confused: Italian and Persian sit close together. Both models
   went on to make exactly that error.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score

from accent_clf.data.datasets import EmbeddingBundle


def linear_probe(
    bundle: EmbeddingBundle, n_splits: int = 5, max_iter: int = 2000
) -> pd.Series:
    """How much accent / gender / speaker information do the embeddings carry?

    The speaker probe is grouped by clip, so it measures whether the model can
    recognise an individual *across* their recordings -- the thing we do not want.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    clf = lambda: LogisticRegression(max_iter=max_iter)  # noqa: E731

    accent = cross_val_score(clf(), bundle.X, bundle.accent, cv=cv).mean()
    gender = cross_val_score(clf(), bundle.X, bundle.gender, cv=cv).mean()
    speaker = cross_val_score(
        clf(),
        bundle.X,
        bundle.speaker,
        cv=GroupKFold(n_splits),
        groups=bundle.clip,
    ).mean()

    return pd.Series(
        {"accent": accent, "gender": gender, "speaker": speaker},
        name="probe_accuracy",
    )


def accent_similarity(bundle: EmbeddingBundle) -> pd.DataFrame:
    """Cosine similarity between the (centred) mean embedding of each accent.

    Off-diagonal values flag the confusable pairs.
    """
    accents = np.unique(bundle.accent)
    means = np.array([bundle.X[bundle.accent == a].mean(axis=0) for a in accents])
    centred = means - means.mean(axis=0)
    return pd.DataFrame(
        cosine_similarity(centred), index=accents, columns=accents
    )


def umap_projection(
    bundle: EmbeddingBundle,
    n_neighbors: int = 30,
    min_dist: float = 0.1,
    random_state: int = 42,
) -> pd.DataFrame:
    """Project embeddings to 2-D for the accent / gender scatter plots."""
    import umap

    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        n_components=2,
        min_dist=min_dist,
        metric="cosine",
        random_state=random_state,
    )
    coords = reducer.fit_transform(bundle.X)
    return pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "accent": bundle.accent,
            "gender": bundle.gender,
            "speaker": bundle.speaker,
        }
    )

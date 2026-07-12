"""Feature transforms applied between embedding and modelling.

Two steps, in order:

1. **Gender removal.** Exploratory analysis showed that pitch, not accent, was
   the dominant axis of variation: male and female voices formed two separate
   clusters even *within* a single accent. We estimate one gender direction on
   the standard (native-English) set -- where gender is not confounded with
   accent -- and project it out of every embedding. Fitting on the standard set
   and applying the same direction everywhere is what prevents leakage.

2. **PCA.** The Inverse-Wishart prior needs ``nu > D``, which is awkward at
   D = 768, and the full-dimensional covariances were badly conditioned. PCA
   (fitted on the standard set, so the prior and the classes share one basis)
   reduces to 300 components, retaining ~96.4% of the variance.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

from accent_clf.data.datasets import EmbeddingBundle


def fit_gender_direction(X: np.ndarray, gender: np.ndarray) -> np.ndarray:
    """Unit vector pointing from the female mean to the male mean."""
    male = X[gender == "male"].mean(axis=0)
    female = X[gender == "female"].mean(axis=0)
    v = male - female
    return v / np.linalg.norm(v)


def remove_direction(X: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Project out the component of every row along ``v``."""
    return X - np.outer(X @ v, v)


class GenderProjector:
    """Estimate the gender axis once, then strip it from every dataset."""

    def __init__(self) -> None:
        self.direction: np.ndarray | None = None

    def fit(self, standard: EmbeddingBundle) -> "GenderProjector":
        """Fit the axis on the standard set, where gender is not tied to accent."""
        self.direction = fit_gender_direction(standard.X, standard.gender)
        return self

    def transform(self, bundle: EmbeddingBundle) -> EmbeddingBundle:
        if self.direction is None:
            raise RuntimeError("call fit() before transform()")
        out = EmbeddingBundle(
            X=remove_direction(bundle.X, self.direction),
            accent=bundle.accent,
            gender=bundle.gender,
            speaker=bundle.speaker,
            clip=bundle.clip,
        )
        return out

    def fit_transform(
        self, standard: EmbeddingBundle, *others: EmbeddingBundle
    ) -> list[EmbeddingBundle]:
        """Fit on ``standard`` and apply the same direction to it and ``others``."""
        self.fit(standard)
        return [self.transform(b) for b in (standard, *others)]


class StandardPCA:
    """PCA fitted on the standard set, so prior and classes share a basis."""

    def __init__(self, n_components: int = 300, random_state: int = 0) -> None:
        self.pca = PCA(n_components=n_components, random_state=random_state)
        self.n_components = n_components

    def fit(self, standard: EmbeddingBundle) -> "StandardPCA":
        self.pca.fit(standard.X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.pca.transform(X)

    def covariance_prior(self, standard: EmbeddingBundle) -> np.ndarray:
        """Full-rank covariance of the standard set in the PCA basis.

        This is the ``Sigma_0`` that the singular class covariances are shrunk
        toward. It is well-conditioned because it is estimated from ~600
        native-English speakers.
        """
        return np.cov(self.transform(standard.X), rowvar=False)

    @property
    def explained_variance(self) -> float:
        return float(self.pca.explained_variance_ratio_.sum())

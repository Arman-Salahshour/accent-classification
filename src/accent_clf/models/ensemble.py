r"""Late-fusion ensemble -- kept as a record of a negative result.

We tested whether the GP could add anything on top of the shrinkage model, by
averaging their posteriors:

.. math::
    p_{ens} = \alpha \, p_{Bayes} + (1 - \alpha) \, p_{GP}

with the Bayesian model on PCA features and the GP on the raw 768-d embeddings
(each on the representation it prefers).

Why we cut it
-------------
Leave-one-speaker-out CV on the 55 support speakers put the optimum at
:math:`\alpha = 0.6`, with accuracy 0.618 -- better than pure Bayes (0.600) and
pure GP (0.436). On the query set it reached **0.75**, which looked like a win.

But that was a single seed. Repeating over five seeds, the ensemble averaged
0.683 against 0.633 for pure Bayes: a mean gain of only +0.050, and an
*inconsistent* one -- no gain on one seed, and an outright drop on another (0.750
-> 0.667).

We had committed in advance to adopting the ensemble only if it improved by at
least one speaker (0.083) **without regressing on any seed**. It failed that
test, so the GP was dropped and the shrinkage model stands alone.

This module reproduces the experiment; it is not part of the final pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class LateFusionEnsemble:
    """Convex combination of two models' posteriors.

    The two models may live in different feature spaces, so ``fit`` and
    ``predict_proba`` take a separate design matrix for each.
    """

    def __init__(self, bayes_model, gp_model, alpha: float = 0.6) -> None:
        self.bayes = bayes_model
        self.gp = gp_model
        self.alpha = alpha
        self.classes_: np.ndarray | None = None

    def fit(
        self,
        X_bayes: np.ndarray,
        X_gp: np.ndarray,
        y: np.ndarray,
    ) -> "LateFusionEnsemble":
        self.bayes.fit(X_bayes, y)
        self.gp.fit(X_gp, y)

        if not np.array_equal(self.bayes.classes_, self.gp.classes_):
            raise ValueError("the two models disagree on the class ordering")
        self.classes_ = self.bayes.classes_
        return self

    def predict_proba(self, X_bayes: np.ndarray, X_gp: np.ndarray) -> np.ndarray:
        p_bayes = self.bayes.predict_proba(X_bayes)
        p_gp = self.gp.predict_proba(X_gp)
        return self.alpha * p_bayes + (1.0 - self.alpha) * p_gp

    def predict(self, X_bayes: np.ndarray, X_gp: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X_bayes, X_gp).argmax(axis=1)]


def sweep_alpha(
    p_bayes: np.ndarray,
    p_gp: np.ndarray,
    y_true: np.ndarray,
    classes: np.ndarray,
    alphas: np.ndarray | None = None,
) -> pd.DataFrame:
    """Accuracy across the mixing weight, given two sets of pre-computed posteriors."""
    if alphas is None:
        alphas = np.linspace(0.0, 1.0, 11)

    rows = []
    for alpha in alphas:
        blended = alpha * p_bayes + (1.0 - alpha) * p_gp
        pred = classes[blended.argmax(axis=1)]
        rows.append({"alpha": alpha, "accuracy": (pred == y_true).mean()})
    return pd.DataFrame(rows)

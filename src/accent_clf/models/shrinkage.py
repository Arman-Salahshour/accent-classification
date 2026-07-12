r"""Model 1: Bayesian covariance shrinkage (the final model).

The problem
-----------
Each accent is modelled as a multivariate Gaussian :math:`\mathcal{N}(\mu_c,
\Sigma_c)`. Both the class-conditional density and the Mahalanobis distance
require :math:`\Sigma_c^{-1}` -- and that inverse is exactly what
:math:`N \ll D` takes away. With ~200-300 windows per accent in a 768-d space,
the empirical covariance

.. math::
    S_c = \frac{1}{N} \sum_i (x_i - \mu)(x_i - \mu)^\top

has rank at most :math:`N - 1`. It is singular, so the classifier cannot even be
evaluated.

The fix
-------
The *mean* is stable even with few samples; only the *covariance* -- the shape --
is unreliable. So we keep the empirical mean and shrink the noisy covariance
toward a prior :math:`\Sigma_0` estimated from ~600 native-English speakers. The
prior is defensible because native and non-native speakers are all speaking
English and share the same broad acoustic structure, even where their means
differ.

The Inverse-Wishart is the conjugate prior for a Gaussian covariance. Its MAP
estimate has a closed form that reduces to a weighted average:

.. math::
    \hat{\Sigma}_c^{MAP} = \lambda \Sigma_0 + (1 - \lambda) S_c,
    \qquad \lambda = \frac{\nu}{\nu + N_c}

When :math:`N_c` is small, :math:`\lambda \to 1` and the estimate leans on the
prior; as data accumulates, it defers to :math:`S_c`. Adding the full-rank prior
is what makes the singular sample covariance positive-definite and invertible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve


class BayesianShrinkageClassifier:
    """QDA on Inverse-Wishart MAP covariances.

    Parameters
    ----------
    sigma_prior:
        Full-rank covariance prior, estimated from the standard set in the same
        (PCA) basis as the training data.
    nu:
        Inverse-Wishart degrees of freedom, i.e. the prior strength. Tuned to
        ~1200; the closed-form value gave poor results.
    eps:
        Small ridge added to the diagonal for numerical stability.
    """

    def __init__(
        self,
        sigma_prior: np.ndarray,
        nu: float = 1200.0,
        eps: float = 1e-6,
    ) -> None:
        self.sigma_prior = sigma_prior
        self.nu = nu
        self.eps = eps
        self.params_: dict[str, dict] = {}
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BayesianShrinkageClassifier":
        """Estimate a mean and a shrunk, Cholesky-factorised covariance per class."""
        self.classes_ = np.unique(y)
        dim = X.shape[1]
        params: dict[str, dict] = {}

        for cls in self.classes_:
            Xc = X[y == cls]
            n = len(Xc)
            lam = self.nu / (self.nu + n)

            sigma = (
                lam * self.sigma_prior
                + (1.0 - lam) * np.cov(Xc, rowvar=False)
                + self.eps * np.eye(dim)
            )
            # Cholesky gives a stable Mahalanobis solve *and* the log-determinant.
            chol = cho_factor(sigma)
            params[cls] = {
                "mu": Xc.mean(axis=0),
                "chol": chol,
                "logdet": 2.0 * np.sum(np.log(np.diag(chol[0]))),
                "n": n,
                "lam": lam,
            }

        total = sum(p["n"] for p in params.values())
        for cls in params:
            params[cls]["logprior"] = np.log(params[cls]["n"] / total)

        self.params_ = params
        return self

    def _scores(self, X: np.ndarray) -> np.ndarray:
        r"""Per-class score, lower is better.

        Taking :math:`-2 \ln` of the softmax numerator and dropping the shared
        constant leaves three interpretable terms:

            score_c = D^2_M(x, mu_c)  +  ln|Sigma_c|  -  2 ln P(c)
                      \___distance__/    \__volume__/    \__prior__/
        """
        if self.classes_ is None:
            raise RuntimeError("call fit() first")

        out = np.empty((len(X), len(self.classes_)))
        for j, cls in enumerate(self.classes_):
            p = self.params_[cls]
            delta = X - p["mu"]
            maha = np.einsum("ij,ij->i", delta, cho_solve(p["chol"], delta.T).T)
            out[:, j] = maha + p["logdet"] - 2.0 * p["logprior"]
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Normalised posteriors over the accent classes (a numerically safe softmax)."""
        logits = -0.5 * self._scores(X)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign each window to the accent with the smallest score."""
        return self.classes_[self._scores(X).argmin(axis=1)]

    def shrinkage_weights(self) -> pd.Series:
        """The lambda actually used for each class -- how far it leaned on the prior."""
        return pd.Series({c: p["lam"] for c, p in self.params_.items()})


def covariance_ranks(X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Demonstrate the singularity: every class covariance has rank <= N - 1."""
    rows = []
    for cls in np.unique(y):
        Xc = X[y == cls]
        rank = np.linalg.matrix_rank(np.cov(Xc, rowvar=False))
        rows.append(
            {"class": cls, "N": len(Xc), "rank": rank, "dim": X.shape[1]}
        )
    return pd.DataFrame(rows)

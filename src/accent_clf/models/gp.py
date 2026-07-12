r"""Model 2: Gaussian Process classifier.

The opposite approach to Model 1. Rather than *estimating* a covariance, the GP
avoids estimating one at all -- it moves the difficulty from the dimension
:math:`D` to the sample size :math:`N`. An RBF kernel

.. math::
    k(x, y) = \exp(-\gamma \|x - y\|^2)

converts pairwise distances into similarities and yields an :math:`N \times N`
Gram matrix that is positive-definite *by construction*. The GP uses it as the
prior covariance over the latent label function, :math:`f \sim \mathcal{GP}(0,
K)`, and predicts a new voice as a similarity-weighted combination of the
training labels. It also gives calibrated uncertainty: a voice far from every
training point is flagged as uncertain rather than confidently misassigned.

What we found
-------------
The configuration sweep was mostly negative. PCA -- essential for the shrinkage
model -- *hurt* the GP (accuracy fell to 0.400); it prefers the raw 768-d
embeddings. Kernel choice barely mattered: Linear and Matern+White performed
much like RBF. Only L2 normalisation clearly helped (macro-F1 0.48 -> 0.56).

The GP's weakness is the Persian class (recall 0.50), which it frequently
assigns to Italian -- exactly the confusion the cosine-similarity heatmap
predicted. This is the known failure mode of the RBF kernel in sparse,
high-dimensional spaces: once pairwise distances concentrate, the kernel can no
longer separate points.

The incompatibility with PCA is also why the two models cannot share one
well-conditioned representation.
"""

from __future__ import annotations

import numpy as np
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, Matern, WhiteKernel
from sklearn.preprocessing import normalize


def build_kernel(name: str = "rbf"):
    """Construct one of the kernels compared in the sweep."""
    name = name.lower()
    if name == "rbf":
        return ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
            length_scale=1.0, length_scale_bounds=(1e-2, 1e3)
        )
    if name in {"linear", "dot"}:
        return ConstantKernel(1.0, (1e-3, 1e3)) * DotProduct(sigma_0=1.0)
    if name == "matern":
        return ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=1.0, nu=1.5
        ) + WhiteKernel(noise_level=1e-3)
    raise ValueError(f"unknown kernel: {name!r} (expected rbf | linear | matern)")


class GPAccentClassifier:
    """GP classifier over window embeddings.

    Parameters
    ----------
    kernel:
        ``"rbf"`` (default), ``"linear"``, or ``"matern"``.
    l2_normalize:
        Project rows onto the unit sphere. The one transform that helped.
    random_state:
        Seed for the internal optimiser restarts.
    """

    def __init__(
        self,
        kernel: str = "rbf",
        l2_normalize: bool = True,
        random_state: int = 0,
        n_restarts: int = 0,
    ) -> None:
        self.kernel_name = kernel
        self.l2_normalize = l2_normalize
        self.random_state = random_state
        self.n_restarts = n_restarts
        self.model_: GaussianProcessClassifier | None = None

    def _prep(self, X: np.ndarray) -> np.ndarray:
        return normalize(X, norm="l2") if self.l2_normalize else X

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GPAccentClassifier":
        """Fit the GP; the length-scale is set by maximising the marginal log-likelihood."""
        self.model_ = GaussianProcessClassifier(
            kernel=build_kernel(self.kernel_name),
            random_state=self.random_state,
            n_restarts_optimizer=self.n_restarts,
        )
        self.model_.fit(self._prep(X), y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("call fit() first")
        return self.model_.predict_proba(self._prep(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("call fit() first")
        return self.model_.predict(self._prep(X))

    @property
    def classes_(self) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("call fit() first")
        return self.model_.classes_

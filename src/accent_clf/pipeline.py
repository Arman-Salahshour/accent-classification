"""The corrected evaluation protocol, in one place.

Everything Phase 0 got wrong is fixed here, and fixed *once*, so that neither
model can accidentally cheat:

* strict speaker-independent splits (support and query never share a speaker);
* the self-recorded set held out entirely as unseen test speakers;
* training data drawn from the many-speaker archive;
* the gender axis fitted on the standard set and projected out everywhere;
* PCA fitted on the standard set (768 -> 300), so prior and classes share a basis;
* window posteriors averaged per speaker before any metric is computed.

Both models are run through this same object, which is what makes the numbers in
the report comparable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from accent_clf.config import Config
from accent_clf.data import load_bundle, make_fewshot_split
from accent_clf.data.datasets import EmbeddingBundle
from accent_clf.evaluation import speaker_level_scores
from accent_clf.features import GenderProjector, StandardPCA
from accent_clf.models.gp import GPAccentClassifier
from accent_clf.models.shrinkage import BayesianShrinkageClassifier


@dataclass
class Draw:
    """One speaker-disjoint draw: support speakers from the archive, held-out test."""

    X_support: np.ndarray  # PCA basis
    y_support: np.ndarray
    X_support_raw: np.ndarray  # 768-d, for the GP
    X_test: np.ndarray
    y_test: np.ndarray
    spk_test: np.ndarray
    X_test_raw: np.ndarray


class AccentPipeline:
    """Load, clean, and split the data; then fit either model on a given draw."""

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or Config()
        self.standard: EmbeddingBundle | None = None
        self.archive: EmbeddingBundle | None = None
        self.test: EmbeddingBundle | None = None
        self.pca: StandardPCA | None = None
        self.sigma_prior: np.ndarray | None = None

    def prepare(self, embeddings_dir: Path | None = None) -> "AccentPipeline":
        """Load the cached bundles, strip gender, and fit PCA + the prior."""
        emb = Path(embeddings_dir or self.cfg.paths.embeddings)

        standard = load_bundle(emb / "standard.pkl")
        archive = load_bundle(emb / "archive.pkl")
        test = load_bundle(emb / "personalized.pkl")

        # Fit the gender axis once, on the standard set, and apply it everywhere.
        projector = GenderProjector().fit(standard)
        self.standard = projector.transform(standard)
        self.archive = projector.transform(archive)
        self.test = projector.transform(test)

        # PCA on the standard set: prior and classes end up in one basis.
        self.pca = StandardPCA(
            n_components=self.cfg.model.pca_components
        ).fit(self.standard)
        self.sigma_prior = self.pca.covariance_prior(self.standard)

        return self

    def draw(self, seed: int, k_support: int | None = None) -> Draw:
        """Sample one speaker-disjoint support set; test is always the unseen set."""
        if self.archive is None or self.pca is None:
            raise RuntimeError("call prepare() first")

        k = k_support or self.cfg.split.k_support
        support_mask, _ = make_fewshot_split(
            self.archive.accent,
            self.archive.speaker,
            n_query=self.cfg.split.n_query,
            k_support=k,
            seed=seed,
        )
        support = self.archive.subset(support_mask)

        return Draw(
            X_support=self.pca.transform(support.X),
            y_support=support.accent,
            X_support_raw=support.X,
            X_test=self.pca.transform(self.test.X),
            y_test=self.test.accent,
            spk_test=self.test.speaker,
            X_test_raw=self.test.X,
        )

    def eval_shrinkage(self, draw: Draw) -> tuple[float, float]:
        """Model 1 on one draw. Uses the PCA features and the covariance prior."""
        model = BayesianShrinkageClassifier(
            sigma_prior=self.sigma_prior,
            nu=self.cfg.model.nu,
            eps=self.cfg.model.eps,
        ).fit(draw.X_support, draw.y_support)

        accuracy, macro_f1, _ = speaker_level_scores(
            model, draw.X_test, draw.y_test, draw.spk_test
        )
        return accuracy, macro_f1

    def eval_gp(self, draw: Draw) -> tuple[float, float]:
        """Model 2 on one draw. Uses raw 768-d embeddings -- PCA hurts the GP."""
        use_pca = self.cfg.model.gp_use_pca
        X_train = draw.X_support if use_pca else draw.X_support_raw
        X_test = draw.X_test if use_pca else draw.X_test_raw

        model = GPAccentClassifier(
            kernel=self.cfg.model.gp_kernel,
            l2_normalize=self.cfg.model.gp_l2_normalize,
        ).fit(X_train, draw.y_support)

        accuracy, macro_f1, _ = speaker_level_scores(
            model, X_test, draw.y_test, draw.spk_test
        )
        return accuracy, macro_f1

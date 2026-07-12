"""Tests for the parts that Phase 0 proved we cannot take on trust."""

from __future__ import annotations

import numpy as np
import pytest

from accent_clf.data.datasets import EmbeddingBundle
from accent_clf.data.splits import make_fewshot_split
from accent_clf.features import fit_gender_direction, remove_direction
from accent_clf.models.shrinkage import BayesianShrinkageClassifier, covariance_ranks

RNG = np.random.default_rng(0)


@pytest.fixture
def toy_bundle() -> EmbeddingBundle:
    """Three accents, six speakers each, ten windows per speaker."""
    accents, speakers, rows = [], [], []
    for accent in ("chinese", "italian", "persian"):
        for s in range(6):
            centre = RNG.normal(size=32)
            for _ in range(10):
                rows.append(centre + 0.1 * RNG.normal(size=32))
                accents.append(accent)
                speakers.append(f"{accent}_{s}")
    n = len(rows)
    return EmbeddingBundle(
        X=np.stack(rows),
        accent=np.array(accents),
        gender=np.array(["male", "female"] * (n // 2)),
        speaker=np.array(speakers),
        clip=np.arange(n),
    )


class TestSplits:
    """The bug that invalidated Phase 0 lived here."""

    def test_support_and_query_never_share_a_speaker(self, toy_bundle):
        sup, qry = make_fewshot_split(
            toy_bundle.accent, toy_bundle.speaker, n_query=2, k_support=3, seed=0
        )
        support_speakers = set(toy_bundle.speaker[sup])
        query_speakers = set(toy_bundle.speaker[qry])
        assert not (support_speakers & query_speakers), "speaker leakage!"

    def test_masks_are_disjoint(self, toy_bundle):
        sup, qry = make_fewshot_split(
            toy_bundle.accent, toy_bundle.speaker, n_query=2, k_support=3
        )
        assert not (sup & qry).any()

    def test_k_support_speakers_per_accent(self, toy_bundle):
        sup, _ = make_fewshot_split(
            toy_bundle.accent, toy_bundle.speaker, n_query=2, k_support=3
        )
        for accent in np.unique(toy_bundle.accent):
            mask = sup & (toy_bundle.accent == accent)
            assert len(np.unique(toy_bundle.speaker[mask])) == 3

    def test_seed_changes_the_draw(self, toy_bundle):
        a, _ = make_fewshot_split(
            toy_bundle.accent, toy_bundle.speaker, n_query=2, k_support=3, seed=0
        )
        b, _ = make_fewshot_split(
            toy_bundle.accent, toy_bundle.speaker, n_query=2, k_support=3, seed=1
        )
        assert not np.array_equal(a, b)


class TestGenderRemoval:
    def test_direction_is_unit_norm(self, toy_bundle):
        v = fit_gender_direction(toy_bundle.X, toy_bundle.gender)
        assert np.isclose(np.linalg.norm(v), 1.0)

    def test_projection_removes_the_component(self, toy_bundle):
        v = fit_gender_direction(toy_bundle.X, toy_bundle.gender)
        cleaned = remove_direction(toy_bundle.X, v)
        assert np.allclose(cleaned @ v, 0.0, atol=1e-10)


class TestShrinkage:
    def test_class_covariances_are_singular(self):
        """The premise of the whole project: N << D means rank deficiency."""
        X = RNG.normal(size=(50, 200))
        y = np.array(["a"] * 25 + ["b"] * 25)
        ranks = covariance_ranks(X, y)
        assert (ranks["rank"] <= ranks["N"] - 1).all()
        assert (ranks["rank"] < ranks["dim"]).all()

    def test_prior_makes_a_singular_covariance_invertible(self):
        """Without the prior this fit would raise; with it, it must not."""
        dim = 40
        X = RNG.normal(size=(20, dim))  # N < D per class
        y = np.array(["a"] * 10 + ["b"] * 10)
        prior = np.eye(dim)

        model = BayesianShrinkageClassifier(sigma_prior=prior, nu=100.0)
        model.fit(X, y)  # must not raise

        proba = model.predict_proba(X)
        assert proba.shape == (20, 2)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_lambda_decreases_as_n_grows(self):
        """More data -> lean less on the prior."""
        dim = 10
        prior = np.eye(dim)
        small = BayesianShrinkageClassifier(prior, nu=100.0).fit(
            RNG.normal(size=(20, dim)), np.array(["a"] * 20)
        )
        large = BayesianShrinkageClassifier(prior, nu=100.0).fit(
            RNG.normal(size=(500, dim)), np.array(["a"] * 500)
        )
        assert small.shrinkage_weights()["a"] > large.shrinkage_weights()["a"]

    def test_posteriors_are_normalised(self, toy_bundle):
        prior = np.eye(toy_bundle.X.shape[1])
        model = BayesianShrinkageClassifier(prior, nu=50.0).fit(
            toy_bundle.X, toy_bundle.accent
        )
        proba = model.predict_proba(toy_bundle.X)
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert (proba >= 0).all()

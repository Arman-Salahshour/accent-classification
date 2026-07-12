"""The two classifiers, plus the late-fusion ensemble that we ultimately cut."""

from accent_clf.models.ensemble import LateFusionEnsemble
from accent_clf.models.gp import GPAccentClassifier
from accent_clf.models.shrinkage import BayesianShrinkageClassifier

__all__ = [
    "BayesianShrinkageClassifier",
    "GPAccentClassifier",
    "LateFusionEnsemble",
]

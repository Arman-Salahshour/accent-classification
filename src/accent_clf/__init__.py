"""Few-shot accent classification with Bayesian shrinkage and Gaussian Processes."""

__version__ = "1.0.0"

from accent_clf.config import Config
from accent_clf.models.gp import GPAccentClassifier
from accent_clf.models.shrinkage import BayesianShrinkageClassifier

__all__ = ["Config", "BayesianShrinkageClassifier", "GPAccentClassifier"]

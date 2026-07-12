"""Central configuration for the accent-classification pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ACCENTS: tuple[str, ...] = ("chinese", "italian", "persian")

#: Speech Accent Archive ``native_language`` -> our accent label.
LANG_MAP: dict[str, str] = {
    "farsi": "persian",
    "italian": "italian",
    "mandarin": "chinese",
}


@dataclass
class AudioConfig:
    """Resampling and windowing parameters for raw audio."""

    sampling_rate: int = 16_000
    win_sec: float = 4.0
    hop_sec: float = 2.0
    min_sec: float = 1.0


@dataclass
class EmbeddingConfig:
    """Frozen self-supervised encoder used purely as a feature extractor."""

    model_id: str = "facebook/wav2vec2-base"
    layer: int = 7  # middle layer: carries accent/phonetics, not word identity
    dim: int = 768


@dataclass
class ModelConfig:
    """Hyper-parameters for both classifiers."""

    # --- Bayesian covariance shrinkage (Model 1) ---
    pca_components: int = 300
    nu: float = 1200.0  # Inverse-Wishart degrees of freedom (prior strength)
    eps: float = 1e-6  # jitter added to the diagonal for numerical stability

    # --- Gaussian Process (Model 2) ---
    gp_kernel: str = "rbf"  # rbf | linear | matern
    gp_use_pca: bool = False  # the GP is better on the raw 768-d embeddings
    gp_l2_normalize: bool = True


@dataclass
class SplitConfig:
    """Speaker-disjoint few-shot split settings."""

    n_query: int = 8
    k_support: int = 20
    seed: int = 0
    n_seeds: int = 5


@dataclass
class Paths:
    """Filesystem layout; override the root via CLI."""

    root: Path = Path("data")
    raw: Path = field(init=False)
    embeddings: Path = field(init=False)
    artifacts: Path = field(init=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.raw = self.root / "raw"
        self.embeddings = self.root / "embeddings"
        self.artifacts = self.root / "artifacts"

    def mkdirs(self) -> None:
        for p in (self.raw, self.embeddings, self.artifacts):
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class Config:
    """Top-level config threaded through the whole pipeline."""

    audio: AudioConfig = field(default_factory=AudioConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    paths: Paths = field(default_factory=Paths)
    accents: tuple[str, ...] = ACCENTS

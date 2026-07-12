# Few-Shot Accent Classification

Recognising the accent of a new speaker — Persian, Italian, or Chinese — from
only a handful of training speakers, using Bayesian inference over
self-supervised speech embeddings.

**Salahshour, Bonnani, Qian, Rabbani** · Statistical Machine Learning, Group G021

---

## The problem

Each accent gives us `N ≈ 200–300` feature windows in a `D = 768` embedding
space. That is `N ≪ D`, and it breaks the obvious approach: the empirical class
covariance

```
S = (1/N) Σ (xᵢ − μ)(xᵢ − μ)ᵀ
```

has rank at most `N − 1`, so it is **singular**, so it cannot be inverted, so no
Gaussian or Mahalanobis classifier can even be evaluated.

| class | N | covariance rank |
|---|---|---|
| Chinese | 324 | 323 / 768 |
| Italian | 259 | 258 / 768 |
| Persian | 224 | 223 / 768 |
| Standard (prior) | ~6649 | **766 / 768** |

Only the large native-English set is close to full rank — which is exactly why it
can serve as a prior. Solving this singularity is the backbone of the project.

## The solution

The **mean** is stable even with few samples; only the **covariance** — the shape
— is unreliable. So we keep the empirical mean and shrink the noisy covariance
toward a full-rank prior estimated from ~600 native-English speakers, using an
Inverse-Wishart (the conjugate prior for a Gaussian covariance):

```
Σ̂ᶜ = λ·Σ₀ + (1 − λ)·Sᶜ,     λ = ν / (ν + Nᶜ)
```

Small `Nᶜ` → lean on the prior. Large `Nᶜ` → defer to the data. Adding the
full-rank prior is what makes the singular sample covariance positive-definite
and invertible.

## Results

Speaker-level accuracy on held-out, self-recorded voices (5 draws, chance = 0.333):

| model | accuracy | macro-F1 |
|---|---|---|
| **Bayesian shrinkage** | **0.667 ± 0.059** | **0.667** |
| Gaussian Process | 0.583 ± 0.059 | 0.582 |

Does the prior actually help? Accuracy vs. the number of support speakers `K`:

| K | 3 | 5 | 10 | 15 | 20 |
|---|---|---|---|---|---|
| with prior | 0.500 | 0.617 | 0.658 | 0.758 | **0.783** |
| without prior | 0.350 | 0.492 | 0.533 | 0.583 | 0.567 |

Without the prior, accuracy simply does not improve with more data — the
covariance estimates stay unstable.

---

## Phase 0: the failure that reset the project

Our first pipeline *appeared* to work, which was the problem. Two bugs:

1. **Information leakage.** We split at the *window* level, so audio from the
   same speaker appeared in both train and test. A speaker-independent split
   revealed the real difficulty (macro-F1 0.247, near chance).
2. **A bad augmentation.** Scaling embedding magnitudes to fabricate samples
   *reduced* accuracy to 0.333 — it distorts the feature space rather than
   producing valid data.

The lesson shaped everything after: with few-shot audio, the main risk is not
underfitting but **obtaining misleadingly good results**. The corrected protocol
lives in `src/accent_clf/pipeline.py` and is enforced by tests, so neither model
can accidentally cheat:

- strict speaker-independent splits (support and query never share a speaker)
- the self-recorded set held out entirely as unseen test speakers
- training data drawn from the many-speaker archive
- the gender axis fitted on the standard set and projected out everywhere
- PCA fitted on the standard set (768 → 300), so prior and classes share a basis
- window posteriors averaged per speaker before any metric is computed

We also cut a promising ensemble for the same reason — see below.

---

## Install

```bash
git clone https://github.com/<you>/accent-classification.git
cd accent-classification
pip install -e ".[audio,viz,dev]"
```

## Data layout

```
data/
├── raw/
│   ├── archive/            # Speech Accent Archive
│   │   ├── speakers_all.csv
│   │   └── recordings/
│   └── personalized/       # our own recordings + held-out test speakers
│       ├── audio_transcriptions.csv
│       └── audios/
└── embeddings/             # cached bundles (written by extract_embeddings.py)
```

## Usage

```bash
# 1. Extract frozen wav2vec2 embeddings (slow; GPU recommended). Run once.
python scripts/extract_embeddings.py --data-root data

# 2. Reproduce the exploratory analysis and the covariance-rank table
python scripts/run_eda.py --data-root data

# 3. Fit the final model
python scripts/train.py --data-root data --nu 1200 --pca 300

# 4. Compare both models over 5 seeds
python scripts/evaluate.py --data-root data --seeds 5

# 5. Reproduce the few-shot curve (with vs. without the prior)
python scripts/evaluate.py --data-root data --fewshot-curve
```

```bash
pytest          # the split tests are the ones that matter
ruff check .
```

## Layout

```
src/accent_clf/
├── config.py           # all hyper-parameters in one place
├── features.py         # gender removal + PCA
├── pipeline.py         # the corrected evaluation protocol
├── evaluation.py       # speaker-level metrics (never window-level)
├── eda.py              # UMAP, linear probe, accent similarity
├── data/
│   ├── datasets.py     # the three sources → one common schema
│   ├── embeddings.py   # frozen wav2vec2, layer 7, mean-pooled
│   └── splits.py       # speaker-disjoint splits (the Phase 0 fix)
└── models/
    ├── shrinkage.py    # Model 1 — Inverse-Wishart QDA ← the final model
    ├── gp.py           # Model 2 — Gaussian Process
    └── ensemble.py     # late fusion — a documented negative result
```

---

## Design decisions worth knowing

**Why layer 7?** The middle layers of wav2vec2 encode accent and phonetic
information; the early layers hold low-level acoustics and the late layers drift
toward word identity.

**Why mean-pool?** It discards rhythm — a real loss — but converts a
variable-length frame sequence into one well-behaved point that a Gaussian can
model. A deliberate trade-off.

**Why remove gender?** Pitch turned out to be a *stronger* signal than accent.
Male and female voices formed two separate clusters even within a single accent.
We fit one gender axis on the standard set (where gender is not confounded with
accent) and project it out of every embedding — fitting it on the standard set is
what prevents leakage.

**Why does PCA help one model and hurt the other?** The Inverse-Wishart prior
needs `ν > D`, which is impractical at 768, and the full-dimensional covariances
were badly conditioned — so the shrinkage model *needs* PCA. The GP does not: its
accuracy fell to 0.400 under PCA, and it wants the raw embeddings. This
incompatibility is also why the two models cannot share one representation.

**Why was the ensemble cut?** Averaging the two posteriors reached **0.75** on
the query set — the best number we saw. But that was a single seed. Across five
seeds it averaged 0.683 vs. 0.633 for pure Bayes: a mean gain of only +0.050, and
an inconsistent one (no gain on one seed, an outright *drop* on another, 0.750 →
0.667). We had committed in advance to adopting it only if it improved by at
least one speaker (0.083) without regressing on any seed. It failed, so we
dropped it. The code stays in `models/ensemble.py` as a record.

## Limitations

- **Persian is the hardest class** — only 23 archive speakers, and it sits close
  to Italian in cosine similarity. Both models confuse the two, exactly as the
  EDA predicted.
- **Mean pooling discards rhythm**, which limits how far accents can be separated.
- **A domain gap remains** between archive recordings and our own: accuracy drops
  from 0.783 (archive query speakers) to 0.667 (self-recorded).

Next steps: more Persian speakers; acoustically meaningful augmentation (e.g.
room-impulse-response perturbation, not magnitude scaling); and isolating the
recording-device effect to close the domain gap.

## License

MIT

#!/usr/bin/env python3
"""Extract and cache frozen wav2vec2 embeddings for all three data sources.

This is the slow step (GPU strongly recommended). Run it once; every other
script reloads the cached bundles.

    python scripts/extract_embeddings.py --data-root data
"""

from __future__ import annotations

import argparse
from pathlib import Path

from accent_clf.config import Config
from accent_clf.data import (
    Wav2Vec2Embedder,
    load_archive,
    load_personalized,
    load_standard,
    save_bundle,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument(
        "--sources",
        nargs="+",
        default=["standard", "archive", "personalized"],
        choices=["standard", "archive", "personalized"],
    )
    p.add_argument("--device", default=None, help="cuda | cpu (auto-detected)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config()
    cfg.paths.root = args.data_root
    cfg.paths.__post_init__()
    cfg.paths.mkdirs()

    embedder = Wav2Vec2Embedder(
        emb_cfg=cfg.embedding, audio_cfg=cfg.audio, device=args.device
    )

    raw = cfg.paths.raw
    loaders = {
        "standard": lambda: load_standard(
            raw / "archive" / "speakers_all.csv", raw / "archive" / "recordings"
        ),
        "archive": lambda: load_archive(
            raw / "archive" / "speakers_all.csv", raw / "archive" / "recordings"
        ),
        "personalized": lambda: load_personalized(
            raw / "personalized" / "audio_transcriptions.csv",
            raw / "personalized" / "audios",
        ),
    }

    for source in args.sources:
        print(f"\n=== {source} ===")
        manifest = loaders[source]()
        print(f"{len(manifest)} clips")

        bundle = embedder.embed_manifest(manifest)
        print(f"{len(bundle)} windows -> {bundle.X.shape}")

        out = cfg.paths.embeddings / f"{source}.pkl"
        save_bundle(bundle, out)
        print(f"cached to {out}")


if __name__ == "__main__":
    main()

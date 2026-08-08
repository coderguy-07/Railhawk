"""
bootstrap.py — Download pre-trained RailHawk model weights.

Usage:
    python scripts/bootstrap.py [--version v0.6.0] [--out mlruns/artifacts/]

TODO: HuggingFace Hub integration is not yet configured.
      Weights will be published at: https://huggingface.co/TODO/railhawk
      Until then, train locally: python -m src.training.trainer --config configs/model_config.yaml
"""
from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download pre-trained RailHawk model weights from HuggingFace Hub."
    )
    parser.add_argument(
        "--version",
        default="v0.6.0",
        help="Model version to download (default: v0.6.0)",
    )
    parser.add_argument(
        "--out",
        default="mlruns/artifacts/",
        help="Output directory for model artifacts (default: mlruns/artifacts/)",
    )
    args = parser.parse_args()

    print(f"RailHawk bootstrap — version {args.version}")
    print()

    # TODO: implement HuggingFace Hub download
    # from huggingface_hub import hf_hub_download
    # hf_hub_download(
    #     repo_id="TODO/railhawk",
    #     filename=f"railhawk-weights-{args.version}.tar.gz",
    #     local_dir=args.out,
    # )

    print("NOTE: Pre-trained weights are not yet available on HuggingFace Hub.")
    print()
    print("To get a working model, train locally:")
    print()
    print("  # 1. Generate synthetic training data")
    print("  python -m src.data.generator --n_transactions 1000000 --output data/synthetic/txns.parquet --seed 42")
    print()
    print("  # 2. Train all models (GPU recommended)")
    print("  python -m src.training.trainer --config configs/model_config.yaml")
    print()
    print("Weights will be published here once the GPU training pipeline is active:")
    print("  https://github.com/coderguy-07/Railhawk/releases")
    print("  https://huggingface.co/TODO/railhawk  (coming soon)")
    print()
    sys.exit(0)


if __name__ == "__main__":
    main()

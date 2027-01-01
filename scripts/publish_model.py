"""Publish the trained forecaster to the Hugging Face Hub (private by default).

    python scripts/publish_model.py --repo-id Nemes001/oilfc-vol-forecaster --dry-run
    python scripts/publish_model.py --repo-id Nemes001/oilfc-vol-forecaster --metrics-dir reports/vol_ovx

Authentication: set the HF_TOKEN environment variable (a token with *write* access) or run
`huggingface-cli login`. The token is read from the environment, never from a command-line
argument, so it does not end up in your shell history.
"""

from __future__ import annotations

import argparse
import os

from oilfc.hub import publish


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--artifact-dir", default="artifacts/vol_forecaster")
    ap.add_argument("--repo-id", default="Nemes001/oilfc-vol-forecaster")
    ap.add_argument("--public", action="store_true", help="make the repo public (default: private)")
    ap.add_argument("--metrics-dir", default=None, help="folder with metrics_*.md to embed in the card")
    ap.add_argument("--license", default="mit")
    ap.add_argument("--dry-run", action="store_true", help="build the card and file list, upload nothing")
    args = ap.parse_args()

    result = publish(
        args.artifact_dir,
        args.repo_id,
        token=os.environ.get("HF_TOKEN"),
        private=not args.public,
        metrics_dir=args.metrics_dir,
        license=args.license,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print("DRY RUN: nothing uploaded\n")
        print(result["card"])
        print(f"\nfiles that would be uploaded: {result['files']}")
        print(f"model sha256: {result['sha256']}")
        return

    print(f"uploaded to {result['url']}")
    print(f"visibility : {'private' if result['private'] else 'PUBLIC'}")
    print(f"revision   : {result['revision']}")
    print(f"sha256     : {result['sha256']}")
    print("\nTo deploy this exact version, set:")
    print(f"  OILFC_HF_REPO={result['repo_id']}")
    print(f"  OILFC_HF_REVISION={result['revision']}")
    print(f"  OILFC_MODEL_SHA256={result['sha256']}")


if __name__ == "__main__":
    main()

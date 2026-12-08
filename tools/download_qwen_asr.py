"""One-time online preparation; the application itself never downloads models."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--size", choices=["0.6B", "1.7B"], default="0.6B")
    args = parser.parse_args()
    from huggingface_hub import HfApi, snapshot_download
    repo = f"Qwen/Qwen3-ASR-{args.size}"
    revision = HfApi().model_info(repo).sha
    print(f"Downloading {repo} at revision {revision} to {args.destination}", flush=True)
    snapshot_download(repo_id=repo, revision=revision, local_dir=str(args.destination),
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "README.md", "LICENSE*"],
        max_workers=2)
    (args.destination / "download_manifest.json").write_text(
        json.dumps({"repo_id": repo, "revision": revision}, indent=2), encoding="utf-8")
    print("Local Qwen3-ASR model is ready.")


if __name__ == "__main__":
    main()

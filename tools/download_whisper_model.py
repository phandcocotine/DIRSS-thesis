"""Download a CTranslate2 faster-whisper model for offline project use.

Run once while internet access is available. Runtime inference remains local and
uses ``local_files_only=True``; it never downloads model files automatically.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


DEFAULT_REPOSITORY = "Systran/faster-whisper-medium"
DEFAULT_TARGET = Path(__file__).resolve().parents[1] / "backend/models/faster-whisper-medium"

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default=DEFAULT_REPOSITORY)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    args = parser.parse_args()
    target = args.target.expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=args.repository,
        local_dir=target,
        allow_patterns=[
            "config.json",
            "model.bin",
            "tokenizer.json",
            "vocabulary.*",
            "preprocessor_config.json",
        ],
    )
    required = [target / "config.json", target / "model.bin", target / "tokenizer.json"]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Downloaded model is incomplete: {', '.join(missing)}")
    size_gib = sum(path.stat().st_size for path in target.rglob("*") if path.is_file()) / 2**30
    print(f"Whisper model ready: {target} ({size_gib:.2f} GiB)")


if __name__ == "__main__":
    main()

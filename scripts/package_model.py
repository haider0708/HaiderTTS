from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping


def _copy_required(source: Path, destination_dir: Path) -> Path:
    if not source.exists():
        raise FileNotFoundError(f"Required model artifact is missing: {source}")
    destination = destination_dir / source.name
    shutil.copy2(source, destination)
    return destination


def package_model(
    checkpoint: str | Path,
    config: str | Path,
    token_list: str | Path,
    output_dir: str | Path = "outputs/model_package",
    metadata: Mapping[str, object] | None = None,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    copied = {
        "checkpoint": _copy_required(Path(checkpoint), output_dir).name,
        "config": _copy_required(Path(config), output_dir).name,
        "token_list": _copy_required(Path(token_list), output_dir).name,
    }
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artifacts": copied,
        "metadata": dict(metadata or {}),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "README.md").write_text(
        "# HaiderTTS Model Package\n\n"
        "Reload this package by using the checkpoint, training config, and token list "
        "recorded in `manifest.json`. The package is produced by the recovered audit "
        "pipeline and is intended to be copied as a single directory.\n",
        encoding="utf-8",
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="conf/smoke_tacotron2.yaml")
    parser.add_argument("--token-list", required=True)
    parser.add_argument("--output-dir", default="outputs/model_package")
    parser.add_argument("--metadata", default="{}")
    args = parser.parse_args()
    metadata = json.loads(args.metadata)
    print(package_model(args.checkpoint, args.config, args.token_list, args.output_dir, metadata))


if __name__ == "__main__":
    main()

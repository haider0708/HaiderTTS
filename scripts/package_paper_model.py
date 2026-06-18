from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def _copy_required(src: Path, dst_dir: Path) -> Path:
    if not src.exists():
        raise FileNotFoundError(f"Required paper model artifact is missing: {src}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    shutil.copy2(src, dst)
    return dst


def package_paper_model(
    output_dir: str | Path,
    from_scratch_checkpoint: str | Path,
    transfer_english_checkpoint: str | Path,
    vocoder_checkpoint: str | Path,
    config: str | Path,
    token_list: str | Path,
    evaluation_report: str | Path,
    metadata: dict[str, object] | None = None,
) -> Path:
    output_dir = Path(output_dir)
    required = [
        Path(from_scratch_checkpoint),
        Path(transfer_english_checkpoint),
        Path(vocoder_checkpoint),
        Path(config),
        Path(token_list),
        Path(evaluation_report),
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required paper model artifact(s) are missing: {missing}")

    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    copied = {
        "from_scratch_checkpoint": _copy_required(Path(from_scratch_checkpoint), output_dir / "acoustic_from_scratch"),
        "transfer_english_checkpoint": _copy_required(
            Path(transfer_english_checkpoint), output_dir / "acoustic_transfer_english"
        ),
        "vocoder_checkpoint": _copy_required(Path(vocoder_checkpoint), output_dir / "vocoder"),
        "config": _copy_required(Path(config), output_dir / "config"),
        "token_list": _copy_required(Path(token_list), output_dir / "tokens"),
        "evaluation_report": _copy_required(Path(evaluation_report), output_dir / "evaluation"),
    }
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_type": "paper_parity",
        "metadata": dict(metadata or {}),
        "artifacts": {key: str(path.relative_to(output_dir)) for key, path in copied.items()},
        "reload": {
            "acoustic": "Use ESPnet2 TTSTask.build_model_from_file with the copied config and checkpoint.",
            "vocoder": "Use Parallel WaveGAN with the copied vocoder checkpoint and matching config.",
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "README.md").write_text(
        "# HaiderTTS Paper-Parity Model Package\n\n"
        "This package contains the paper-mode acoustic checkpoints, Parallel WaveGAN vocoder checkpoint, "
        "token list, configuration, and evaluation evidence. It is separate from the tiny smoke package.\n\n"
        "## Reload\n\n"
        "- Load acoustic checkpoints with ESPnet2 using the packaged config and token list.\n"
        "- Load the vocoder with the matching Parallel WaveGAN configuration.\n"
        "- Review `manifest.json` before publishing or comparing against the LREC paper.\n",
        encoding="utf-8",
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/paper/model_package")
    parser.add_argument("--from-scratch-checkpoint", required=True)
    parser.add_argument("--transfer-english-checkpoint", required=True)
    parser.add_argument("--vocoder-checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--token-list", required=True)
    parser.add_argument("--evaluation-report", required=True)
    parser.add_argument("--metadata", default="{}")
    args = parser.parse_args()
    print(
        package_paper_model(
            output_dir=args.output_dir,
            from_scratch_checkpoint=args.from_scratch_checkpoint,
            transfer_english_checkpoint=args.transfer_english_checkpoint,
            vocoder_checkpoint=args.vocoder_checkpoint,
            config=args.config,
            token_list=args.token_list,
            evaluation_report=args.evaluation_report,
            metadata=json.loads(args.metadata),
        )
    )


if __name__ == "__main__":
    main()

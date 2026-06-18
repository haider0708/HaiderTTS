from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import yaml


def _archive_entries(archive: Path) -> tuple[list[str], list[str]]:
    with zipfile.ZipFile(archive) as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupt zip member in {archive}: {bad_member}")
        names = zf.namelist()
    checkpoints = [name for name in names if name.endswith((".pth", ".pt", "checkpoint.pth"))]
    configs = [name for name in names if name.endswith("config.yaml")]
    return checkpoints, configs


def _config_tts_from_archive(archive: Path, config_name: str | None) -> str | None:
    if config_name is None:
        return None
    with zipfile.ZipFile(archive) as zf:
        config = yaml.safe_load(zf.read(config_name).decode("utf-8")) or {}
    tts = config.get("tts")
    return str(tts) if tts is not None else None


def _select_archive(archives: list[Path], expected_tts: str | None) -> tuple[Path, list[str], list[str], str | None]:
    inspected: list[tuple[Path, list[str], list[str], str | None]] = []
    for archive in archives:
        checkpoints, configs = _archive_entries(archive)
        tts = _config_tts_from_archive(archive, configs[0] if configs else None)
        inspected.append((archive, checkpoints, configs, tts))
    if expected_tts:
        for archive, checkpoints, configs, tts in inspected:
            if tts == expected_tts:
                return archive, checkpoints, configs, tts
        raise ValueError(f"No archive with tts={expected_tts!r} found in {[str(path) for path in archives]}")
    return inspected[0]


def audit_transfer_checkpoint(
    pretrained_dir: str | Path = "downloads/pretrained",
    extract_dir: str | Path | None = None,
    load_with_espnet: bool = False,
    expected_tts: str | None = None,
) -> dict[str, object]:
    pretrained_dir = Path(pretrained_dir)
    extract_dir = Path(extract_dir) if extract_dir else pretrained_dir / "extracted"
    archives = sorted(pretrained_dir.glob("*.zip"))
    report: dict[str, object] = {
        "pretrained_dir": str(pretrained_dir),
        "extract_dir": str(extract_dir),
        "archives": [str(path) for path in archives],
        "valid_archives": [],
        "selected_archive": None,
        "expected_tts": expected_tts,
        "selected_tts": None,
        "checkpoint_candidates": [],
        "config_candidates": [],
        "espnet_load": None,
    }
    if not archives:
        raise FileNotFoundError(f"No Zenodo checkpoint archives found in {pretrained_dir}")
    for archive in archives:
        _archive_entries(archive)
        report["valid_archives"].append(str(archive))
    selected_archive, checkpoints, configs, selected_tts = _select_archive(archives, expected_tts)
    report["selected_archive"] = str(selected_archive)
    report["selected_tts"] = selected_tts
    report["checkpoint_candidates"].extend(checkpoints)
    report["config_candidates"].extend(configs)
    if not report["checkpoint_candidates"]:
        raise FileNotFoundError("No checkpoint candidate was found inside Zenodo archive")
    if load_with_espnet:
        if not report["config_candidates"]:
            raise FileNotFoundError("No config.yaml was found inside Zenodo archive")
        shutil.rmtree(extract_dir, ignore_errors=True)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(selected_archive) as zf:
            zf.extractall(extract_dir)
        config = report["config_candidates"][0]
        checkpoint = report["checkpoint_candidates"][0]
        cwd = Path.cwd()
        try:
            import os

            os.chdir(extract_dir)
            from espnet2.tasks.tts import TTSTask

            model, train_args = TTSTask.build_model_from_file(config, checkpoint, device="cpu")
        finally:
            os.chdir(cwd)
        report["espnet_load"] = {
            "ok": True,
            "model_class": type(model).__name__,
            "tts": getattr(train_args, "tts", None),
            "matches_expected_tts": expected_tts is None or getattr(train_args, "tts", None) == expected_tts,
            "config": str(extract_dir / config),
            "checkpoint": str(extract_dir / checkpoint),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained-dir", default="downloads/pretrained")
    parser.add_argument("--extract-dir", default=None)
    parser.add_argument("--load-with-espnet", action="store_true")
    parser.add_argument("--expected-tts", default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            audit_transfer_checkpoint(args.pretrained_dir, args.extract_dir, args.load_with_espnet, args.expected_tts),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

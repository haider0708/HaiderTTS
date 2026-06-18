from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def _container_path(path: Path) -> str:
    return path.as_posix()


def build_espnet_infer_command(
    espnet_root: Path,
    checkpoint: Path,
    output_dir: Path,
    text: Path,
    train_config: Path | None = None,
    ngpu: int = 1,
) -> list[str]:
    train_config = train_config or checkpoint.parent / "config.yaml"
    return [
        sys.executable,
        "-m",
        "espnet2.bin.tts_inference",
        "--output_dir",
        _container_path(output_dir),
        "--ngpu",
        str(ngpu),
        "--data_path_and_name_and_type",
        f"{_container_path(text)},text,text",
        "--train_config",
        _container_path(train_config),
        "--model_file",
        _container_path(checkpoint),
    ]


def run_espnet_inference(
    espnet_root: str | Path = "/opt/espnet",
    checkpoint: str | Path = "exp/espnet_smoke_tacotron2/valid.loss.ave.pth",
    output_dir: str | Path = "outputs/espnet_smoke",
    output_wav: str | Path = "outputs/espnet_smoke_inference.wav",
    text: str | Path = "espnet_work/data/test/text",
    train_config: str | Path | None = None,
    ngpu: int = 1,
) -> int:
    command = build_espnet_infer_command(
        Path(espnet_root),
        Path(checkpoint),
        Path(output_dir),
        Path(text),
        Path(train_config) if train_config else None,
        ngpu=ngpu,
    )
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    exit_code = subprocess.call(command)
    if exit_code != 0:
        return exit_code
    wavs = sorted((Path(output_dir) / "wav").glob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"ESPnet inference completed but no WAV was found under {Path(output_dir) / 'wav'}")
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wavs[0], output_wav)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--espnet-root", default="/opt/espnet")
    parser.add_argument("--checkpoint", default="exp/espnet_smoke_tacotron2/valid.loss.ave.pth")
    parser.add_argument("--output-dir", default="outputs/espnet_smoke")
    parser.add_argument("--output-wav", default="outputs/espnet_smoke_inference.wav")
    parser.add_argument("--text", default="espnet_work/data/test/text")
    parser.add_argument("--train-config", default=None)
    parser.add_argument("--ngpu", type=int, default=1)
    args = parser.parse_args()
    raise SystemExit(
        run_espnet_inference(
            args.espnet_root,
            args.checkpoint,
            args.output_dir,
            args.output_wav,
            args.text,
            args.train_config,
            args.ngpu,
        )
    )


if __name__ == "__main__":
    main()

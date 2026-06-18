from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def _container_path(path: Path) -> str:
    return path.as_posix()


def build_paper_infer_command(
    checkpoint: Path,
    train_config: Path,
    text: Path,
    output_dir: Path,
    vocoder_checkpoint: Path | None = None,
    vocoder_config: Path | None = None,
    ngpu: int = 1,
) -> list[str]:
    command = [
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
    if vocoder_checkpoint is not None:
        command.extend(["--vocoder_file", _container_path(vocoder_checkpoint)])
    if vocoder_config is not None:
        command.extend(["--vocoder_config", _container_path(vocoder_config)])
    return command


def run_paper_inference(
    checkpoint: str | Path,
    train_config: str | Path,
    text: str | Path = "espnet_work_paper/data_phn/test/text",
    output_dir: str | Path = "outputs/paper/inference",
    output_wav: str | Path = "outputs/paper/paper_inference.wav",
    vocoder_checkpoint: str | Path | None = None,
    vocoder_config: str | Path | None = None,
    ngpu: int = 1,
    require_vocoder: bool = False,
    print_command: bool = False,
) -> int:
    checkpoint = Path(checkpoint)
    train_config = Path(train_config)
    text = Path(text)
    output_dir = Path(output_dir)
    output_wav = Path(output_wav)
    vocoder_checkpoint_path = Path(vocoder_checkpoint) if vocoder_checkpoint else None
    vocoder_config_path = Path(vocoder_config) if vocoder_config else None
    if require_vocoder and (vocoder_checkpoint_path is None or vocoder_config_path is None):
        raise ValueError("--require-vocoder needs --vocoder-checkpoint and --vocoder-config")
    command = build_paper_infer_command(
        checkpoint=checkpoint,
        train_config=train_config,
        text=text,
        output_dir=output_dir,
        vocoder_checkpoint=vocoder_checkpoint_path,
        vocoder_config=vocoder_config_path,
        ngpu=ngpu,
    )
    if print_command:
        print(" ".join(command))
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    exit_code = subprocess.call(command)
    if exit_code != 0:
        return exit_code
    wavs = sorted((output_dir / "wav").glob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"ESPnet paper inference completed but no WAV was found under {output_dir / 'wav'}")
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wavs[0], output_wav)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train-config", required=True)
    parser.add_argument("--text", default="espnet_work_paper/data_phn/test/text")
    parser.add_argument("--output-dir", default="outputs/paper/inference")
    parser.add_argument("--output-wav", default="outputs/paper/paper_inference.wav")
    parser.add_argument("--vocoder-checkpoint", default=None)
    parser.add_argument("--vocoder-config", default=None)
    parser.add_argument("--ngpu", type=int, default=1)
    parser.add_argument("--require-vocoder", action="store_true")
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    raise SystemExit(
        run_paper_inference(
            checkpoint=args.checkpoint,
            train_config=args.train_config,
            text=args.text,
            output_dir=args.output_dir,
            output_wav=args.output_wav,
            vocoder_checkpoint=args.vocoder_checkpoint,
            vocoder_config=args.vocoder_config,
            ngpu=args.ngpu,
            require_vocoder=args.require_vocoder,
            print_command=args.print_command,
        )
    )


if __name__ == "__main__":
    main()

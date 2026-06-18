from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _container_path(path: Path) -> str:
    return path.as_posix()


def create_char_token_list(data_dir: str | Path, output_path: str | Path) -> Path:
    data_dir = Path(data_dir)
    output_path = Path(output_path)
    chars: set[str] = set()
    for split in ("train", "dev", "test"):
        text_path = data_dir / split / "text"
        if not text_path.exists():
            continue
        for line in text_path.read_text(encoding="utf-8").splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                continue
            chars.update(char for char in parts[1] if char != " ")
            if " " in parts[1]:
                chars.add("<space>")
    if not chars:
        raise ValueError(f"No text tokens found under {data_dir}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(["<blank>", "<unk>", *sorted(chars)]) + "\n",
        encoding="utf-8",
    )
    return output_path


def create_key_file(text_path: str | Path, output_path: str | Path) -> Path:
    text_path = Path(text_path)
    output_path = Path(output_path)
    keys = []
    for line in text_path.read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if parts:
            keys.append(parts[0])
    if not keys:
        raise ValueError(f"No utterance IDs found in {text_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(keys) + "\n", encoding="utf-8")
    return output_path


def build_espnet_train_command(
    espnet_root: Path,
    data_dir: Path,
    exp_dir: Path,
    config: Path,
    token_list: Path,
    train_shape_file: Path,
    valid_shape_file: Path,
    resume: bool = False,
    max_iters: int = 2,
    ngpu: int = 1,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "espnet2.bin.tts_train",
        "--config",
        _container_path(config),
        "--token_list",
        _container_path(token_list),
        "--output_dir",
        _container_path(exp_dir),
        "--ngpu",
        str(ngpu),
        "--use_preprocessor",
        "true",
        "--token_type",
        "char",
        "--cleaner",
        "none",
        "--g2p",
        "none",
        "--normalize",
        "None",
        "--resume",
        str(resume).lower(),
        "--num_iters_per_epoch",
        str(max_iters),
        "--max_epoch",
        "1",
        "--batch_type",
        "unsorted",
        "--valid_batch_type",
        "unsorted",
        "--batch_size",
        "1",
        "--valid_batch_size",
        "1",
        "--train_shape_file",
        _container_path(train_shape_file),
        "--valid_shape_file",
        _container_path(valid_shape_file),
        "--train_data_path_and_name_and_type",
        f"{_container_path(data_dir / 'train' / 'wav.scp')},speech,sound",
        "--train_data_path_and_name_and_type",
        f"{_container_path(data_dir / 'train' / 'text')},text,text",
        "--valid_data_path_and_name_and_type",
        f"{_container_path(data_dir / 'dev' / 'wav.scp')},speech,sound",
        "--valid_data_path_and_name_and_type",
        f"{_container_path(data_dir / 'dev' / 'text')},text,text",
    ]


def run_espnet_smoke_training(
    espnet_root: str | Path = "/opt/espnet",
    data_dir: str | Path = "espnet_work/data",
    exp_dir: str | Path = "exp/espnet_smoke_tacotron2",
    config: str | Path = "conf/smoke_tacotron2.yaml",
    token_list: str | Path | None = None,
    max_iters: int = 2,
    ngpu: int = 1,
    resume: bool = False,
) -> int:
    exp_dir = Path(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(data_dir)
    token_list = Path(token_list) if token_list else exp_dir / "tokens.txt"
    create_char_token_list(data_dir, token_list)
    train_shape_file = create_key_file(data_dir / "train" / "text", exp_dir / "train_keys.txt")
    valid_shape_file = create_key_file(data_dir / "dev" / "text", exp_dir / "valid_keys.txt")
    command = build_espnet_train_command(
        Path(espnet_root),
        data_dir,
        exp_dir,
        Path(config),
        token_list,
        train_shape_file,
        valid_shape_file,
        resume=resume,
        max_iters=max_iters,
        ngpu=ngpu,
    )
    return subprocess.call(command)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--espnet-root", default="/opt/espnet")
    parser.add_argument("--data-dir", default="espnet_work/data")
    parser.add_argument("--exp-dir", default="exp/espnet_smoke_tacotron2")
    parser.add_argument("--config", default="conf/smoke_tacotron2.yaml")
    parser.add_argument("--token-list", default=None)
    parser.add_argument("--max-iters", type=int, default=2)
    parser.add_argument("--ngpu", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    raise SystemExit(
        run_espnet_smoke_training(
            args.espnet_root,
            args.data_dir,
            args.exp_dir,
            args.config,
            args.token_list,
            args.max_iters,
            args.ngpu,
            args.resume,
        )
    )


if __name__ == "__main__":
    main()

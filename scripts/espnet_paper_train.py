from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PaperTrainingProfile:
    name: str
    config: str
    exp_dir: str
    sample_rate: int
    reduction_factor: int
    bce_pos_weight: float
    learning_rate: float
    max_epoch: int
    num_iters_per_epoch: int
    batch_bins_6gb: int
    token_type: str = "phn"
    init_param_suffix: str | None = None


PAPER_TRAINING_PROFILES = {
    "from_scratch": PaperTrainingProfile(
        name="from_scratch",
        config="conf/paper_tacotron2_from_scratch_6gb.yaml",
        exp_dir="exp/paper/from_scratch",
        sample_rate=44100,
        reduction_factor=5,
        bce_pos_weight=20.0,
        learning_rate=5.0e-4,
        max_epoch=250,
        num_iters_per_epoch=500,
        batch_bins_6gb=1600000,
    ),
    "transfer_english": PaperTrainingProfile(
        name="transfer_english",
        config="conf/paper_tacotron2_transfer_english_6gb.yaml",
        exp_dir="exp/paper/transfer_english",
        sample_rate=22050,
        reduction_factor=3,
        bce_pos_weight=20.0,
        learning_rate=1.0e-3,
        max_epoch=120,
        num_iters_per_epoch=200,
        batch_bins_6gb=1200000,
        init_param_suffix=":::tts.enc.embed",
    ),
}


def _container_path(path: Path) -> str:
    return path.as_posix()


def create_token_list(data_dir: str | Path, output_path: str | Path, token_type: str = "phn") -> Path:
    data_dir = Path(data_dir)
    output_path = Path(output_path)
    tokens: set[str] = set()
    for split in ("train", "dev", "test"):
        text_path = data_dir / split / "text"
        if not text_path.exists():
            continue
        for line in text_path.read_text(encoding="utf-8").splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                continue
            text = parts[1]
            if token_type == "phn":
                tokens.update(token for token in text.split() if token)
            else:
                tokens.update(char for char in text if char != " ")
                if " " in text:
                    tokens.add("<space>")
    if not tokens:
        raise ValueError(f"No {token_type} tokens found under {data_dir}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(["<blank>", "<unk>", *sorted(tokens)]) + "\n", encoding="utf-8")
    return output_path


def create_key_file(text_path: str | Path, output_path: str | Path) -> Path:
    text_path = Path(text_path)
    output_path = Path(output_path)
    rows = []
    for line in text_path.read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if not parts:
            continue
        token_count = len(parts[1].split()) if len(parts) == 2 else 1
        rows.append(f"{parts[0]} {max(1, token_count)}")
    if not rows:
        raise ValueError(f"No utterance IDs found in {text_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return output_path


def find_pretrained_checkpoint(pretrained_root: str | Path) -> Path:
    pretrained_root = Path(pretrained_root)
    candidates = [path for path in pretrained_root.rglob("*.pth") if path.is_file() and path.stat().st_size > 0]
    if not candidates:
        raise FileNotFoundError(f"No .pth checkpoint found under {pretrained_root}")

    def rank(path: Path) -> tuple[int, str]:
        name = path.name
        if name == "checkpoint.pth":
            return (0, str(path))
        if "train.loss.ave" in name:
            return (1, str(path))
        if "valid.loss.ave" in name:
            return (2, str(path))
        return (3, str(path))

    return sorted(candidates, key=rank)[0]


def build_paper_train_command(
    data_dir: Path,
    exp_dir: Path,
    config: Path,
    token_list: Path,
    train_shape_file: Path,
    valid_shape_file: Path,
    profile: PaperTrainingProfile,
    *,
    pretrained_checkpoint: Path | None = None,
    ngpu: int = 1,
    resume: bool = True,
    max_epoch: int | None = None,
    num_iters_per_epoch: int | None = None,
    batch_bins: int | None = None,
) -> list[str]:
    command = [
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
        profile.token_type,
        "--cleaner",
        "none",
        "--g2p",
        "none",
        "--normalize",
        "None",
        "--resume",
        str(resume).lower(),
        "--num_iters_per_epoch",
        str(num_iters_per_epoch or profile.num_iters_per_epoch),
        "--max_epoch",
        str(max_epoch or profile.max_epoch),
        "--batch_type",
        "numel",
        "--valid_batch_type",
        "numel",
        "--batch_bins",
        str(batch_bins or profile.batch_bins_6gb),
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
    if pretrained_checkpoint is not None:
        suffix = profile.init_param_suffix or ""
        command.extend(["--init_param", f"{_container_path(pretrained_checkpoint)}{suffix}"])
        command.extend(["--ignore_init_mismatch", "true"])
    return command


def run_paper_training(
    profile_name: str,
    data_dir: str | Path,
    exp_dir: str | Path | None = None,
    config: str | Path | None = None,
    token_list: str | Path | None = None,
    pretrained_checkpoint: str | Path | None = None,
    pretrained_dir: str | Path = "downloads/pretrained/extracted",
    ngpu: int = 1,
    resume: bool = True,
    max_epoch: int | None = None,
    num_iters_per_epoch: int | None = None,
    batch_bins: int | None = None,
    print_command: bool = False,
) -> int:
    profile = PAPER_TRAINING_PROFILES[profile_name]
    data_dir = Path(data_dir)
    exp_dir = Path(exp_dir or profile.exp_dir)
    config = Path(config or profile.config)
    token_list = Path(token_list) if token_list else exp_dir / "tokens.txt"
    exp_dir.mkdir(parents=True, exist_ok=True)
    if print_command:
        checkpoint_path = None
        if profile.init_param_suffix is not None:
            checkpoint_path = Path(pretrained_checkpoint) if pretrained_checkpoint else find_pretrained_checkpoint(pretrained_dir)
        command = build_paper_train_command(
            data_dir,
            exp_dir,
            config,
            token_list,
            exp_dir / "train_keys.txt",
            exp_dir / "valid_keys.txt",
            profile,
            pretrained_checkpoint=checkpoint_path,
            ngpu=ngpu,
            resume=resume,
            max_epoch=max_epoch,
            num_iters_per_epoch=num_iters_per_epoch,
            batch_bins=batch_bins,
        )
        print(" ".join(command))
        return 0
    create_token_list(data_dir, token_list, token_type=profile.token_type)
    train_shape_file = create_key_file(data_dir / "train" / "text", exp_dir / "train_keys.txt")
    valid_shape_file = create_key_file(data_dir / "dev" / "text", exp_dir / "valid_keys.txt")
    checkpoint_path = None
    if profile.init_param_suffix is not None:
        checkpoint_path = Path(pretrained_checkpoint) if pretrained_checkpoint else find_pretrained_checkpoint(pretrained_dir)
    command = build_paper_train_command(
        data_dir,
        exp_dir,
        config,
        token_list,
        train_shape_file,
        valid_shape_file,
        profile,
        pretrained_checkpoint=checkpoint_path,
        ngpu=ngpu,
        resume=resume,
        max_epoch=max_epoch,
        num_iters_per_epoch=num_iters_per_epoch,
        batch_bins=batch_bins,
    )
    return subprocess.call(command)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(PAPER_TRAINING_PROFILES), required=True)
    parser.add_argument("--data-dir", default="espnet_work_paper/data_phn")
    parser.add_argument("--exp-dir", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--token-list", default=None)
    parser.add_argument("--pretrained-checkpoint", default=None)
    parser.add_argument("--pretrained-dir", default="downloads/pretrained/extracted")
    parser.add_argument("--ngpu", type=int, default=1)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-epoch", type=int, default=None)
    parser.add_argument("--num-iters-per-epoch", type=int, default=None)
    parser.add_argument("--batch-bins", type=int, default=None)
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    raise SystemExit(
        run_paper_training(
            profile_name=args.profile,
            data_dir=args.data_dir,
            exp_dir=args.exp_dir,
            config=args.config,
            token_list=args.token_list,
            pretrained_checkpoint=args.pretrained_checkpoint,
            pretrained_dir=args.pretrained_dir,
            ngpu=args.ngpu,
            resume=not args.no_resume,
            max_epoch=args.max_epoch,
            num_iters_per_epoch=args.num_iters_per_epoch,
            batch_bins=args.batch_bins,
            print_command=args.print_command,
        )
    )


if __name__ == "__main__":
    main()

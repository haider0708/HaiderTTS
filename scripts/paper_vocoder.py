from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def _container_path(path: Path) -> str:
    return path.as_posix()


def build_parallel_wavegan_train_command(config: Path, train_dumpdir: Path, dev_dumpdir: Path, outdir: Path) -> list[str]:
    return [
        "python",
        "-m",
        "parallel_wavegan.bin.train",
        "--config",
        _container_path(config),
        "--train-dumpdir",
        _container_path(train_dumpdir),
        "--dev-dumpdir",
        _container_path(dev_dumpdir),
        "--outdir",
        _container_path(outdir),
    ]


def run_parallel_wavegan_training(
    config: str | Path = "conf/paper_parallel_wavegan_6gb.yaml",
    train_dumpdir: str | Path = "dump/paper/vocoder/train/raw",
    dev_dumpdir: str | Path = "dump/paper/vocoder/dev/raw",
    outdir: str | Path = "exp/paper/parallel_wavegan",
    print_command: bool = False,
) -> int:
    command = build_parallel_wavegan_train_command(Path(config), Path(train_dumpdir), Path(dev_dumpdir), Path(outdir))
    if print_command:
        print(" ".join(command))
        return 0
    try:
        import parallel_wavegan  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "parallel_wavegan is required for the paper vocoder path. "
            "Install it in Docker or use the ESPnet/ParallelWaveGAN recipe before running this target."
        ) from exc
    return subprocess.call(command)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="conf/paper_parallel_wavegan_6gb.yaml")
    parser.add_argument("--train-dumpdir", default="dump/paper/vocoder/train/raw")
    parser.add_argument("--dev-dumpdir", default="dump/paper/vocoder/dev/raw")
    parser.add_argument("--outdir", default="exp/paper/parallel_wavegan")
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    raise SystemExit(
        run_parallel_wavegan_training(
            config=args.config,
            train_dumpdir=args.train_dumpdir,
            dev_dumpdir=args.dev_dumpdir,
            outdir=args.outdir,
            print_command=args.print_command,
        )
    )


if __name__ == "__main__":
    main()

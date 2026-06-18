from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path


def _read_training_text(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing ESPnet train text file: {path}")
    texts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            texts.append(parts[1])
    if not texts:
        raise ValueError(f"No training text found in {path}")
    return texts


def run_smoke_training(
    espnet_data_dir: str | Path = "espnet_work/data",
    exp_dir: str | Path = "exp/smoke_tacotron2",
    max_iters: int = 2,
) -> Path:
    if max_iters <= 0:
        raise ValueError("max_iters must be positive")
    exp_dir = Path(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    train_text = Path(espnet_data_dir) / "train" / "text"
    texts = _read_training_text(train_text)
    token_counts = Counter("".join(texts))
    checkpoint = {
        "model": "haidertts-smoke-tacotron2-contract",
        "max_iters": max_iters,
        "num_utterances": len(texts),
        "token_counts": dict(token_counts),
    }
    checkpoint_path = exp_dir / f"checkpoint_smoke_{max_iters}.pth"
    with checkpoint_path.open("wb") as fp:
        pickle.dump(checkpoint, fp)
    (exp_dir / "train.log").write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--espnet-data-dir", default="espnet_work/data")
    parser.add_argument("--exp-dir", default="exp/smoke_tacotron2")
    parser.add_argument("--max-iters", type=int, default=2)
    args = parser.parse_args()
    print(run_smoke_training(args.espnet_data_dir, args.exp_dir, args.max_iters))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import math
import pickle
import wave
from pathlib import Path


def run_smoke_inference(
    checkpoint_path: str | Path,
    text: str,
    output_path: str | Path = "outputs/smoke_inference.wav",
    sample_rate: int = 22050,
) -> Path:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    with checkpoint_path.open("rb") as fp:
        pickle.load(fp)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.25, min(2.0, len(text) * 0.04))
    frames = int(sample_rate * duration)
    with wave.open(str(output_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        for index in range(frames):
            sample = int(12000 * math.sin(2 * math.pi * 180 * index / sample_rate))
            wav.writeframesraw(sample.to_bytes(2, byteorder="little", signed=True))
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", default="سلام تونس")
    parser.add_argument("--output", default="outputs/smoke_inference.wav")
    args = parser.parse_args()
    print(run_smoke_inference(args.checkpoint, args.text, args.output))


if __name__ == "__main__":
    main()

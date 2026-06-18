from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path


PRETRAINED_MODELS = {
    "tacotron2_ljspeech": {
        "url": (
            "https://zenodo.org/records/3989498/files/"
            "tts_train_tacotron2_raw_phn_tacotron_g2p_en_no_space_train.loss.best.zip?download=1"
        ),
        "expected_tts": "tacotron2",
        "description": "ESPnet LJSpeech Tacotron2 phoneme checkpoint for paper-mode English transfer.",
    },
    "transformer_ljspeech_legacy": {
        "url": (
            "https://zenodo.org/records/4925105/files/"
            "tts_train_transformer_raw_char_tacotron_train.loss.ave.zip?download=1"
        ),
        "expected_tts": "transformer",
        "description": "Legacy Transformer-TTS checkpoint kept for audit/backward compatibility.",
    },
}
DEFAULT_PRETRAINED_MODEL = "tacotron2_ljspeech"
DEFAULT_ZENODO_URL = PRETRAINED_MODELS[DEFAULT_PRETRAINED_MODEL]["url"]


def download_checkpoint(
    output_dir: str | Path,
    url: str | None = None,
    model: str = DEFAULT_PRETRAINED_MODEL,
) -> Path:
    if url is None:
        if model not in PRETRAINED_MODELS:
            raise ValueError(f"Unknown pretrained model {model!r}; choices: {sorted(PRETRAINED_MODELS)}")
        url = PRETRAINED_MODELS[model]["url"]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = url.split("/files/", maxsplit=1)[-1].split("?", maxsplit=1)[0]
    output_path = output_dir / filename
    if output_path.exists() and output_path.stat().st_size > 0:
        return output_path
    urllib.request.urlretrieve(url, output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="downloads/pretrained")
    parser.add_argument("--model", choices=sorted(PRETRAINED_MODELS), default=DEFAULT_PRETRAINED_MODEL)
    parser.add_argument("--url", default=None)
    args = parser.parse_args()
    print(download_checkpoint(args.output_dir, args.url, args.model))


if __name__ == "__main__":
    main()

# HaiderTTS Notice

HaiderTTS is maintained by Haider as a Tunisian Arabic text-to-speech recovery and modernization project.

This repository can fetch, process, or train with third-party resources. Keep this notice with redistributed code, model packages, reports, or research outputs.

## Third-Party Sources

- Seed text source: `achermiti/derja` on Hugging Face is used by the seed-fetch tooling when available.
- Audio and sentence pages: Derja.Ninja is used as the audio/text source for the recreation pipeline. Follow the site's terms and preserve source metadata in audit outputs.
- TTS framework: ESPnet is used for Tacotron2 training and inference.
- Vocoder framework: Parallel WaveGAN is used for the paper-faithful vocoder path.
- Transfer checkpoint: an ESPnet LJSpeech Tacotron2 checkpoint from Zenodo is used for English transfer-learning checks.

## License Notes

The repository license is documented in `LICENCE.md`. Some downloaded datasets, webpages, audio files, and pretrained checkpoints may have their own licenses or usage restrictions. Verify those terms before redistribution, public demos, commercial use, or publishing derived model artifacts.

## Research Notes

Paper-mode commands in this repository reproduce a documented Tunisian Arabic TTS workflow as a technical target. Subjective MOS results must be collected manually; the project only prepares the listening set and scoring files.

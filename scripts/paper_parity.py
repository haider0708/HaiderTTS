from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd


ARABIC_DIACRITIC_RE = re.compile(r"[\u064b-\u065f\u0670]")
ARABIC_LETTER_RE = re.compile(r"[\u0600-\u06ff]")
DIGIT_RE = re.compile(r"\d")
PROBLEMATIC_PHONEME_CHARS = {"\u06a4", "\u06a8", "\u067e"}


@dataclass(frozen=True)
class PaperCorpusTarget:
    total_segments: int = 1493
    total_words: int = 20925
    total_phonemes: int = 115966
    total_characters: int = 113221
    total_duration_seconds: float = 3 * 3600 + 32
    mean_clip_duration: float = 7.24
    min_clip_duration: float = 3.11
    max_clip_duration: float = 16.3
    distinct_words: int = 4491
    distinct_phonemes: int = 76
    train_segments: int = 1384
    dev_segments: int = 65
    test_segments: int = 44
    sample_rate_hz: int = 44100


@dataclass(frozen=True)
class CorpusStats:
    total_segments: int
    total_duration_seconds: float
    mean_clip_duration: float | None
    min_clip_duration: float | None
    max_clip_duration: float | None
    total_words: int
    distinct_words: int
    total_characters: int
    sample_rates: dict[int, int]
    speakers: dict[str, int]
    missing_audio_paths: int
    rows_with_digits: int
    rows_with_problematic_chars: int
    rows_without_arabic_diacritics: int


PAPER_CORPUS_TARGET = PaperCorpusTarget()


PAPER_OBJECTIVE_TARGETS = {
    "ground_truth": {"wer": 34.4, "cer": 9.21},
    "from_scratch": {"mcd": 5.95, "wer": 40.0, "cer": 11.04},
    "transfer_english": {"mcd": 5.53, "wer": 35.0, "cer": 9.41},
    "transfer_arabic": {"mcd": 6.86, "wer": 43.6, "cer": 15.6},
    "transfer_french": {"mcd": 10.43, "wer": 76.0, "cer": 40.6},
}

PAPER_SUBJECTIVE_TARGETS = {
    "ground_truth": {"mos": 4.78},
    "from_scratch": {"mos": 2.86},
    "transfer_english": {"mos": 3.88},
}


def build_paper_claim_rows() -> list[dict[str, str]]:
    target = PAPER_CORPUS_TARGET
    return [
        {
            "phase": "Source",
            "paper_target": "Derja.Ninja dictionary data under CC-BY-SA 4.0",
            "repo_artifact": "downloads/seed/tunsi_english_data.csv and data_paper/raw/scraped/",
        },
        {
            "phase": "Corpus",
            "paper_target": str(target.total_segments),
            "repo_artifact": "data_paper/processed/complete_text_dataset.tsv row count",
        },
        {
            "phase": "Corpus",
            "paper_target": f"{target.total_duration_seconds:.0f} seconds",
            "repo_artifact": "sum(duration) in complete_text_dataset.tsv",
        },
        {
            "phase": "Split",
            "paper_target": f"train/dev/test = {target.train_segments}/{target.dev_segments}/{target.test_segments}",
            "repo_artifact": "data_paper/manifests/phn/{train,dev,test}.tsv",
        },
        {
            "phase": "Text",
            "paper_target": "Buckwalter then phoneme conversion with sil boundaries",
            "repo_artifact": "complete_text_dataset_buckwalter.tsv and complete_text_dataset_phonemes.tsv",
        },
        {
            "phase": "Acoustic",
            "paper_target": "Tacotron2 from scratch: r=5, bce_pos_weight=20, lr=5e-4, 250 epochs, 44.1kHz",
            "repo_artifact": "conf/paper_tacotron2_from_scratch_6gb.yaml",
        },
        {
            "phase": "Transfer",
            "paper_target": "Tacotron2 English LJSpeech transfer: r=3, bce_pos_weight=20, lr=1e-3, 120 epochs, 22.05kHz",
            "repo_artifact": "conf/paper_tacotron2_transfer_english_6gb.yaml",
        },
        {
            "phase": "Vocoder",
            "paper_target": "Parallel WaveGAN selected after comparing MelGAN, HiFi-GAN, and Parallel WaveGAN",
            "repo_artifact": "conf/paper_parallel_wavegan_6gb.yaml and outputs/paper/vocoder/",
        },
        {
            "phase": "Evaluation",
            "paper_target": f"MCD/WER/CER targets: {PAPER_OBJECTIVE_TARGETS}",
            "repo_artifact": "outputs/paper/evaluation/evaluation_report.json",
        },
        {
            "phase": "Evaluation",
            "paper_target": f"MOS targets: {PAPER_SUBJECTIVE_TARGETS}; MOS is manual only",
            "repo_artifact": "outputs/paper/evaluation/mos_listening_set.tsv",
        },
    ]


def _read_metadata(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Paper metadata file does not exist: {path}")
    return pd.read_csv(path, sep="\t")


def _text_values(df: pd.DataFrame) -> Iterable[str]:
    if "tgt_text" not in df.columns:
        return []
    return (str(value) for value in df["tgt_text"].fillna(""))


def compute_corpus_stats(complete_tsv: str | Path) -> CorpusStats:
    complete_tsv = Path(complete_tsv)
    df = _read_metadata(complete_tsv)
    durations = [float(value) for value in df.get("duration", pd.Series(dtype=float)).fillna(0.0)]
    texts = list(_text_values(df))
    words = [word for text in texts for word in text.split()]
    sample_rates = {
        int(rate): int(count)
        for rate, count in df.get("sample_rate", pd.Series(dtype=int)).value_counts().sort_index().items()
    }
    speakers = {
        str(speaker): int(count)
        for speaker, count in df.get("speaker", pd.Series(dtype=str)).value_counts().sort_index().items()
    }
    audio_values = [str(value) for value in df.get("audio", pd.Series(dtype=str)).fillna("")]
    return CorpusStats(
        total_segments=int(len(df.index)),
        total_duration_seconds=round(sum(durations), 2),
        mean_clip_duration=round(sum(durations) / len(durations), 2) if durations else None,
        min_clip_duration=round(min(durations), 2) if durations else None,
        max_clip_duration=round(max(durations), 2) if durations else None,
        total_words=len(words),
        distinct_words=len(set(words)),
        total_characters=sum(len(text.replace(" ", "")) for text in texts),
        sample_rates=sample_rates,
        speakers=speakers,
        missing_audio_paths=sum(1 for value in audio_values if value and not Path(value).exists()),
        rows_with_digits=sum(1 for text in texts if DIGIT_RE.search(text)),
        rows_with_problematic_chars=sum(1 for text in texts if any(char in text for char in PROBLEMATIC_PHONEME_CHARS)),
        rows_without_arabic_diacritics=sum(
            1 for text in texts if ARABIC_LETTER_RE.search(text) and not ARABIC_DIACRITIC_RE.search(text)
        ),
    )


def _comparison(status: str, observed, target, note: str = "") -> dict[str, object]:
    return {"status": status, "observed": observed, "target": target, "note": note}


def _within(observed: float | None, target: float, tolerance: float) -> bool:
    return observed is not None and math.isclose(observed, target, abs_tol=tolerance)


def compare_corpus_to_targets(stats: CorpusStats, target: PaperCorpusTarget = PAPER_CORPUS_TARGET) -> dict[str, dict[str, object]]:
    only_paper_rate = stats.sample_rates == {target.sample_rate_hz: stats.total_segments}
    sample_rate_status = "PASS" if only_paper_rate else "WARN"
    return {
        "total_segments": _comparison(
            "PASS" if stats.total_segments == target.total_segments else "MISMATCH",
            stats.total_segments,
            target.total_segments,
        ),
        "total_duration_seconds": _comparison(
            "PASS" if _within(stats.total_duration_seconds, target.total_duration_seconds, 120.0) else "MISMATCH",
            stats.total_duration_seconds,
            target.total_duration_seconds,
            "120 second tolerance allows small trim/download drift.",
        ),
        "mean_clip_duration": _comparison(
            "PASS" if _within(stats.mean_clip_duration, target.mean_clip_duration, 0.25) else "WARN",
            stats.mean_clip_duration,
            target.mean_clip_duration,
        ),
        "sample_rate": _comparison(
            sample_rate_status,
            stats.sample_rates,
            {target.sample_rate_hz: target.total_segments},
            "Paper final corpus is 44.1kHz; 48kHz rows should be reviewed or resampled for paper parity.",
        ),
        "speaker": _comparison(
            "PASS" if len(stats.speakers) == 1 else "WARN",
            stats.speakers,
            "one male speaker",
        ),
        "text_cleaning_review": _comparison(
            "WARN"
            if stats.rows_with_digits or stats.rows_with_problematic_chars or stats.rows_without_arabic_diacritics
            else "PASS",
            {
                "rows_with_digits": stats.rows_with_digits,
                "rows_with_problematic_chars": stats.rows_with_problematic_chars,
                "rows_without_arabic_diacritics": stats.rows_without_arabic_diacritics,
            },
            "manual number normalization, problematic-char rejection, and diacritization review",
        ),
    }


def _row_issues(row: pd.Series) -> list[str]:
    issues: list[str] = []
    text = str(row.get("tgt_text", ""))
    duration = float(row.get("duration", 0.0) or 0.0)
    audio = str(row.get("audio", ""))
    if duration < 2.0 or duration > 10.0:
        issues.append("duration_outside_paper_range")
    if DIGIT_RE.search(text):
        issues.append("contains_digit")
    if any(char in text for char in PROBLEMATIC_PHONEME_CHARS):
        issues.append("contains_problematic_phoneme_char")
    if ARABIC_LETTER_RE.search(text) and not ARABIC_DIACRITIC_RE.search(text):
        issues.append("missing_arabic_diacritics")
    if re.search(r"[A-Za-z\u00c0-\u017f]", text):
        issues.append("possible_french_or_latin_loanword")
    if audio and not Path(audio).exists():
        issues.append("audio_path_missing")
    return issues


def write_manual_review_manifest(complete_tsv: str | Path, output_path: str | Path) -> Path:
    complete_tsv = Path(complete_tsv)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = _read_metadata(complete_tsv)
    rows = []
    for _, row in df.iterrows():
        issues = _row_issues(row)
        if not issues:
            continue
        rows.append(
            {
                "id": str(row.get("id", "")),
                "audio": str(row.get("audio", "")),
                "duration": float(row.get("duration", 0.0) or 0.0),
                "text": str(row.get("tgt_text", "")),
                "issues": issues,
                "review_status": "needs_manual_review",
            }
        )
    output_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    return output_path


def _artifact_status(path: Path) -> str:
    if path.is_dir():
        return "EXISTS" if any(path.iterdir()) else "EMPTY_DIR"
    if path.exists():
        return "EXISTS"
    return "MISSING"


def _format_markdown_table(rows: list[dict[str, object]], columns: list[str]) -> list[str]:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values = [str(row.get(column, "")).replace("|", "\\|") for column in columns]
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _known_gap_rows(exp_root: Path, outputs_root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    transfer_log = outputs_root / "transfer_english_tiny_probe_failure.log"
    transfer_tiny_checkpoint = exp_root / "transfer_english_tacotron2_tiny_verify" / "1epoch.pth"
    if transfer_tiny_checkpoint.exists():
        rows.append(
            {
                "phase": "English transfer checkpoint load",
                "status": "RESOLVED_TINY_VERIFY",
                "evidence": str(transfer_tiny_checkpoint),
                "next_action": "Run full train-paper-transfer-english on the full paper corpus.",
            }
        )
    elif transfer_log.exists():
        rows.append(
            {
                "phase": "English transfer",
                "status": "BLOCKED_VERIFIED",
                "evidence": str(transfer_log),
                "next_action": "Use a Tacotron2-compatible LJSpeech checkpoint or add a Transformer-transfer profile.",
            }
        )
    if _artifact_status(exp_root / "parallel_wavegan") == "MISSING":
        rows.append(
            {
                "phase": "Parallel WaveGAN",
                "status": "NOT_RUN",
                "evidence": str(exp_root / "parallel_wavegan"),
                "next_action": "Create PWG dump features and run train-paper-vocoder.",
            }
        )
    if _artifact_status(outputs_root / "inference") == "MISSING":
        rows.append(
            {
                "phase": "Paper vocoder inference",
                "status": "WAITING",
                "evidence": str(outputs_root / "inference"),
                "next_action": "Run infer-paper after transfer and vocoder checkpoints exist.",
            }
        )
    return rows


def write_paper_parity_report(
    output_path: str | Path = "docs/paper_parity.md",
    data_root: str | Path = "data_paper",
    manifest_root: str | Path = "data_paper/manifests/phn",
    espnet_data_dir: str | Path = "espnet_work_paper/data_phn",
    exp_root: str | Path = "exp/paper",
    outputs_root: str | Path = "outputs/paper",
) -> Path:
    output_path = Path(output_path)
    data_root = Path(data_root)
    manifest_root = Path(manifest_root)
    espnet_data_dir = Path(espnet_data_dir)
    exp_root = Path(exp_root)
    outputs_root = Path(outputs_root)
    complete_tsv = data_root / "processed" / "complete_text_dataset.tsv"
    manual_review_path = data_root / "manual_review" / "paper_manual_review.jsonl"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    claim_rows = build_paper_claim_rows()
    artifact_rows = [
        {"artifact": "complete_text_dataset.tsv", "path": complete_tsv, "status": _artifact_status(complete_tsv)},
        {
            "artifact": "complete_text_dataset_buckwalter.tsv",
            "path": data_root / "processed" / "complete_text_dataset_buckwalter.tsv",
            "status": _artifact_status(data_root / "processed" / "complete_text_dataset_buckwalter.tsv"),
        },
        {
            "artifact": "complete_text_dataset_phonemes.tsv",
            "path": data_root / "processed" / "complete_text_dataset_phonemes.tsv",
            "status": _artifact_status(data_root / "processed" / "complete_text_dataset_phonemes.tsv"),
        },
        {"artifact": "phoneme train.tsv", "path": manifest_root / "train.tsv", "status": _artifact_status(manifest_root / "train.tsv")},
        {"artifact": "ESPnet phoneme text", "path": espnet_data_dir / "train" / "text", "status": _artifact_status(espnet_data_dir / "train" / "text")},
        {"artifact": "from-scratch checkpoint", "path": exp_root / "from_scratch", "status": _artifact_status(exp_root / "from_scratch")},
        {
            "artifact": "tiny from-scratch verification checkpoint",
            "path": exp_root / "from_scratch_tiny_verify" / "1epoch.pth",
            "status": _artifact_status(exp_root / "from_scratch_tiny_verify" / "1epoch.pth"),
        },
        {"artifact": "English transfer checkpoint", "path": exp_root / "transfer_english", "status": _artifact_status(exp_root / "transfer_english")},
        {
            "artifact": "tiny English transfer verification checkpoint",
            "path": exp_root / "transfer_english_tacotron2_tiny_verify" / "1epoch.pth",
            "status": _artifact_status(exp_root / "transfer_english_tacotron2_tiny_verify" / "1epoch.pth"),
        },
        {"artifact": "Parallel WaveGAN vocoder", "path": exp_root / "parallel_wavegan", "status": _artifact_status(exp_root / "parallel_wavegan")},
        {"artifact": "paper inference WAVs", "path": outputs_root / "inference", "status": _artifact_status(outputs_root / "inference")},
        {
            "artifact": "tiny acoustic-only verification WAV",
            "path": outputs_root / "tiny_verify_inference.wav",
            "status": _artifact_status(outputs_root / "tiny_verify_inference.wav"),
        },
        {"artifact": "paper evaluation report", "path": outputs_root / "evaluation" / "evaluation_report.json", "status": _artifact_status(outputs_root / "evaluation" / "evaluation_report.json")},
        {
            "artifact": "English transfer probe failure log",
            "path": outputs_root / "transfer_english_tiny_probe_failure.log",
            "status": _artifact_status(outputs_root / "transfer_english_tiny_probe_failure.log"),
        },
    ]

    lines = [
        "# HaiderTTS Paper-Parity Acceptance Contract",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        "This report maps the LREC-COLING 2024 paper claims to local reproducible artifacts. "
        "It is stricter than the tiny ESPnet smoke audit: smoke proves mechanics, while this document tracks paper reproduction.",
        "",
        "## Paper Claim Map",
        "",
        *_format_markdown_table(claim_rows, ["phase", "paper_target", "repo_artifact"]),
        "",
        "## Current Artifact Status",
        "",
        *_format_markdown_table(
            [{key: str(value) for key, value in row.items()} for row in artifact_rows],
            ["artifact", "path", "status"],
        ),
        "",
    ]

    known_gaps = _known_gap_rows(exp_root, outputs_root)
    if known_gaps:
        lines.extend(
            [
                "## Known Gaps And Blockers",
                "",
                *_format_markdown_table(known_gaps, ["phase", "status", "evidence", "next_action"]),
                "",
            ]
        )

    if complete_tsv.exists():
        stats = compute_corpus_stats(complete_tsv)
        comparisons = compare_corpus_to_targets(stats)
        write_manual_review_manifest(complete_tsv, manual_review_path)
        lines.extend(
            [
                "## Observed Corpus Stats",
                "",
                "```json",
                json.dumps(asdict(stats), ensure_ascii=False, indent=2),
                "```",
                "",
                "## Paper Target Comparison",
                "",
                "```json",
                json.dumps(comparisons, ensure_ascii=False, indent=2),
                "```",
                "",
                "## Manual Review Manifest",
                "",
                f"- Path: `{manual_review_path}`",
                "- Purpose: rows needing the manual correction/diacritization review described by the paper.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## Observed Corpus Stats",
                "",
                "NOT_VERIFIED: `complete_text_dataset.tsv` does not exist yet for the paper data root.",
                "",
                "## Manual Review Manifest",
                "",
                "NOT_VERIFIED: run paper data recreation before creating the manual review manifest.",
                "",
            ]
        )

    lines.extend(
        [
            "## Evaluation Targets",
            "",
            "```json",
            json.dumps(
                {
                    "objective": PAPER_OBJECTIVE_TARGETS,
                    "subjective": PAPER_SUBJECTIVE_TARGETS,
                    "mos_policy": "Manual listening only; never synthesize or infer MOS scores automatically.",
                },
                ensure_ascii=False,
                indent=2,
            ),
            "```",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-path", default="docs/paper_parity.md")
    parser.add_argument("--data-root", default="data_paper")
    parser.add_argument("--manifest-root", default="data_paper/manifests/phn")
    parser.add_argument("--espnet-data-dir", default="espnet_work_paper/data_phn")
    parser.add_argument("--exp-root", default="exp/paper")
    parser.add_argument("--outputs-root", default="outputs/paper")
    args = parser.parse_args()
    print(
        write_paper_parity_report(
            output_path=args.output_path,
            data_root=args.data_root,
            manifest_root=args.manifest_root,
            espnet_data_dir=args.espnet_data_dir,
            exp_root=args.exp_root,
            outputs_root=args.outputs_root,
        )
    )


if __name__ == "__main__":
    main()

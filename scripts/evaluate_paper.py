from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from scripts.paper_parity import PAPER_OBJECTIVE_TARGETS, PAPER_SUBJECTIVE_TARGETS


def _levenshtein(reference: list[str], hypothesis: list[str]) -> int:
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (0 if ref_item == hyp_item else 1),
                )
            )
        previous = current
    return previous[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref_tokens = reference.split()
    hyp_tokens = hypothesis.split()
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    return _levenshtein(ref_tokens, hyp_tokens) / len(ref_tokens)


def character_error_rate(reference: str, hypothesis: str) -> float:
    ref_chars = list(reference.replace(" ", ""))
    hyp_chars = list(hypothesis.replace(" ", ""))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return _levenshtein(ref_chars, hyp_chars) / len(ref_chars)


def read_kaldi_text(path: str | Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            mapping[parts[0]] = parts[1]
    return mapping


def evaluate_text_metrics(reference_by_id: Mapping[str, str], hypothesis_by_id: Mapping[str, str]) -> dict[str, object]:
    common_ids = sorted(set(reference_by_id).intersection(hypothesis_by_id))
    if not common_ids:
        raise ValueError("No overlapping utterance IDs between references and hypotheses")
    total_ref_words = 0
    total_word_distance = 0
    total_ref_chars = 0
    total_char_distance = 0
    for utt_id in common_ids:
        reference = reference_by_id[utt_id]
        hypothesis = hypothesis_by_id[utt_id]
        ref_words = reference.split()
        ref_chars = list(reference.replace(" ", ""))
        total_ref_words += len(ref_words)
        total_word_distance += _levenshtein(ref_words, hypothesis.split())
        total_ref_chars += len(ref_chars)
        total_char_distance += _levenshtein(ref_chars, list(hypothesis.replace(" ", "")))
    wer = total_word_distance / total_ref_words if total_ref_words else 0.0
    cer = total_char_distance / total_ref_chars if total_ref_chars else 0.0
    return {
        "evaluated_utterances": len(common_ids),
        "word_distance": total_word_distance,
        "word_reference_count": total_ref_words,
        "wer_percent": round(wer * 100, 2),
        "character_distance": total_char_distance,
        "character_reference_count": total_ref_chars,
        "cer_percent": round(cer * 100, 2),
    }


def write_evaluation_report(
    reference_text: str | Path,
    hypothesis_text: str | Path | None = None,
    output_dir: str | Path = "outputs/paper/evaluation",
    mcd_pairs: str | Path | None = None,
    asr_source: str = "not_configured",
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    blockers = []
    text_metrics = None
    if hypothesis_text is None or not Path(hypothesis_text).exists():
        blockers.append(
            {
                "phase": "asr",
                "detail": "No ASR hypothesis text was provided; WER/CER cannot be computed from synthesized audio.",
            }
        )
    else:
        text_metrics = evaluate_text_metrics(read_kaldi_text(reference_text), read_kaldi_text(hypothesis_text))
    if mcd_pairs is None:
        blockers.append(
            {
                "phase": "mcd",
                "detail": "MCD pair manifest was not provided. Supply reference/synthesized WAV pairs to compute MCD.",
            }
        )
    if asr_source == "not_configured":
        blockers.append(
            {
                "phase": "asr",
                "detail": "ASR source is not_configured; WER/CER here use provided hypothesis text, not decoded TTS audio.",
            }
        )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "paper_targets": {
            "objective": PAPER_OBJECTIVE_TARGETS,
            "subjective": PAPER_SUBJECTIVE_TARGETS,
        },
        "text_metrics": text_metrics,
        "mcd": None,
        "asr_source": asr_source,
        "blockers": blockers,
        "mos_policy": "MOS is manual listening only; this command only prepares objective evidence.",
    }
    report_path = output_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return report_path


def write_mos_listening_set(test_text: str | Path, output_path: str | Path, limit: int = 20) -> Path:
    rows = []
    for index, (utt_id, text) in enumerate(read_kaldi_text(test_text).items()):
        if index >= limit:
            break
        rows.append({"utt_id": utt_id, "text": text, "score_1_to_5": "", "notes": ""})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "utt_id\ttext\tscore_1_to_5\tnotes\n"
        + "\n".join(f"{row['utt_id']}\t{row['text']}\t\t" for row in rows)
        + ("\n" if rows else ""),
        encoding="utf-8",
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--hypothesis-text", default=None)
    parser.add_argument("--output-dir", default="outputs/paper/evaluation")
    parser.add_argument("--mcd-pairs", default=None)
    parser.add_argument("--asr-source", default="not_configured")
    parser.add_argument("--mos-test-text", default=None)
    args = parser.parse_args()
    report = write_evaluation_report(
        reference_text=args.reference_text,
        hypothesis_text=args.hypothesis_text,
        output_dir=args.output_dir,
        mcd_pairs=args.mcd_pairs,
        asr_source=args.asr_source,
    )
    if args.mos_test_text:
        write_mos_listening_set(args.mos_test_text, Path(args.output_dir) / "mos_listening_set.tsv")
    print(report)


if __name__ == "__main__":
    main()

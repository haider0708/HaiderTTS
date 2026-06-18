import json
from pathlib import Path

import pandas as pd

from scripts.paper_parity import (
    PAPER_CORPUS_TARGET,
    build_paper_claim_rows,
    compare_corpus_to_targets,
    compute_corpus_stats,
    write_manual_review_manifest,
    write_paper_parity_report,
)


def _write_complete_dataset(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "id": "utt1",
                "audio": str(path.parent / "wav" / "utt1.wav"),
                "sample_rate": 44100,
                "speaker": "SP1",
                "duration": 3.0,
                "tgt_text": "\u0633\u0644\u0627\u0645 \u062a\u0648\u0646\u0633",
            },
            {
                "id": "utt2",
                "audio": str(path.parent / "wav" / "utt2.wav"),
                "sample_rate": 44100,
                "speaker": "SP1",
                "duration": 7.0,
                "tgt_text": "\u0639\u0627\u0645 2024",
            },
            {
                "id": "utt3",
                "audio": str(path.parent / "wav" / "utt3.wav"),
                "sample_rate": 48000,
                "speaker": "SP1",
                "duration": 16.3,
                "tgt_text": "\u0643\u0644\u0645\u0629 \u06a4",
            },
        ]
    ).to_csv(path, sep="\t")


def test_paper_claim_rows_include_lrec_targets():
    rows = build_paper_claim_rows()

    assert any(row["paper_target"] == str(PAPER_CORPUS_TARGET.total_segments) for row in rows)
    assert any("Parallel WaveGAN" in row["paper_target"] for row in rows)
    assert any("3.88" in row["paper_target"] for row in rows)
    assert any("MCD" in row["paper_target"] for row in rows)


def test_corpus_stats_compare_against_full_paper_targets(tmp_path):
    complete_tsv = tmp_path / "data_paper" / "processed" / "complete_text_dataset.tsv"
    _write_complete_dataset(complete_tsv)

    stats = compute_corpus_stats(complete_tsv)
    comparisons = compare_corpus_to_targets(stats)

    assert stats.total_segments == 3
    assert stats.total_duration_seconds == 26.3
    assert stats.sample_rates == {44100: 2, 48000: 1}
    assert comparisons["total_segments"]["status"] == "MISMATCH"
    assert comparisons["total_segments"]["target"] == 1493
    assert comparisons["sample_rate"]["status"] == "WARN"
    assert comparisons["text_cleaning_review"]["status"] == "WARN"


def test_manual_review_manifest_flags_paper_cleaning_risks(tmp_path):
    complete_tsv = tmp_path / "data_paper" / "processed" / "complete_text_dataset.tsv"
    review_path = tmp_path / "manual_review.jsonl"
    _write_complete_dataset(complete_tsv)

    write_manual_review_manifest(complete_tsv, review_path)

    rows = [json.loads(line) for line in review_path.read_text(encoding="utf-8").splitlines()]
    issues = {issue for row in rows for issue in row["issues"]}
    assert "contains_digit" in issues
    assert "contains_problematic_phoneme_char" in issues
    assert "duration_outside_paper_range" in issues


def test_missing_diacritics_requires_manual_review_warning(tmp_path):
    complete_tsv = tmp_path / "data_paper" / "processed" / "complete_text_dataset.tsv"
    complete_tsv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "id": "utt1",
                "audio": "",
                "sample_rate": 44100,
                "speaker": "SP1",
                "duration": 7.0,
                "tgt_text": "\u0633\u0644\u0627\u0645",
            }
        ]
    ).to_csv(complete_tsv, sep="\t")

    comparisons = compare_corpus_to_targets(compute_corpus_stats(complete_tsv))

    assert comparisons["text_cleaning_review"]["status"] == "WARN"
    assert comparisons["text_cleaning_review"]["observed"]["rows_without_arabic_diacritics"] == 1


def test_write_paper_parity_report_documents_artifacts_and_gaps(tmp_path):
    complete_tsv = tmp_path / "data_paper" / "processed" / "complete_text_dataset.tsv"
    report_path = tmp_path / "docs" / "paper_parity.md"
    transfer_log = tmp_path / "outputs" / "paper" / "transfer_english_tiny_probe_failure.log"
    _write_complete_dataset(complete_tsv)
    transfer_log.parent.mkdir(parents=True)
    transfer_log.write_text("Unexpected key(s) in state_dict", encoding="utf-8")

    write_paper_parity_report(
        output_path=report_path,
        data_root=tmp_path / "data_paper",
        manifest_root=tmp_path / "data_paper" / "manifests" / "phn",
        espnet_data_dir=tmp_path / "espnet_work_paper" / "data_phn",
        exp_root=tmp_path / "exp" / "paper",
        outputs_root=tmp_path / "outputs" / "paper",
    )

    report = report_path.read_text(encoding="utf-8")
    assert "Paper-Parity Acceptance Contract" in report
    assert "1493" in report
    assert "MISMATCH" in report
    assert "Manual Review Manifest" in report
    assert "Known Gaps And Blockers" in report
    assert "BLOCKED_VERIFIED" in report


def test_write_paper_parity_report_marks_transfer_blocker_resolved_by_tiny_checkpoint(tmp_path):
    complete_tsv = tmp_path / "data_paper" / "processed" / "complete_text_dataset.tsv"
    report_path = tmp_path / "docs" / "paper_parity.md"
    transfer_log = tmp_path / "outputs" / "paper" / "transfer_english_tiny_probe_failure.log"
    transfer_checkpoint = tmp_path / "exp" / "paper" / "transfer_english_tacotron2_tiny_verify" / "1epoch.pth"
    _write_complete_dataset(complete_tsv)
    transfer_log.parent.mkdir(parents=True)
    transfer_log.write_text("old transformer mismatch", encoding="utf-8")
    transfer_checkpoint.parent.mkdir(parents=True)
    transfer_checkpoint.write_text("checkpoint", encoding="utf-8")

    write_paper_parity_report(
        output_path=report_path,
        data_root=tmp_path / "data_paper",
        manifest_root=tmp_path / "data_paper" / "manifests" / "phn",
        espnet_data_dir=tmp_path / "espnet_work_paper" / "data_phn",
        exp_root=tmp_path / "exp" / "paper",
        outputs_root=tmp_path / "outputs" / "paper",
    )

    report = report_path.read_text(encoding="utf-8")
    assert "English transfer checkpoint load" in report
    assert "RESOLVED_TINY_VERIFY" in report
    assert "BLOCKED_VERIFIED" not in report

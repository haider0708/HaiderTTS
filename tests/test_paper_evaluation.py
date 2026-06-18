import json

from scripts.evaluate_paper import character_error_rate, evaluate_text_metrics, word_error_rate, write_evaluation_report


def test_word_and_character_error_rates_use_levenshtein_distance():
    assert word_error_rate("a b c", "a x c") == 1 / 3
    assert character_error_rate("abcd", "abxd") == 1 / 4


def test_evaluate_text_metrics_returns_percentages():
    metrics = evaluate_text_metrics({"utt1": "a b c"}, {"utt1": "a x c"})

    assert metrics["wer_percent"] == 33.33
    assert metrics["cer_percent"] == 33.33
    assert metrics["evaluated_utterances"] == 1


def test_write_evaluation_report_documents_missing_asr_blocker(tmp_path):
    refs = tmp_path / "refs.txt"
    hyps = tmp_path / "hyps.txt"
    refs.write_text("utt1 a b c\n", encoding="utf-8")
    hyps.write_text("utt1 a x c\n", encoding="utf-8")

    report_path = write_evaluation_report(
        reference_text=refs,
        hypothesis_text=hyps,
        output_dir=tmp_path / "evaluation",
        mcd_pairs=None,
        asr_source="not_configured",
    )

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["text_metrics"]["wer_percent"] == 33.33
    asr_blockers = [blocker for blocker in payload["blockers"] if blocker["phase"] == "asr"]
    assert asr_blockers
    assert "not_configured" in asr_blockers[0]["detail"]

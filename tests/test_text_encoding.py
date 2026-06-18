from pathlib import Path


def test_recovered_files_do_not_contain_mojibake():
    paths = [
        Path("Makefile"),
        Path("docs/recovery.md"),
        Path("docs/full_audit.md"),
        Path("docs/paper_parity.md"),
        Path("docs/e2e_runbook.md"),
        Path("scripts/infer_smoke.py"),
        Path("scripts/audit_pipeline.py"),
        Path("dataset_recreation/constants.py"),
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "Ø" not in text
        assert "Ù" not in text


def test_makefile_smoke_text_is_arabic():
    text = Path("Makefile").read_text(encoding="utf-8")
    assert "SMOKE_TEXT ?= سلام تونس" in text

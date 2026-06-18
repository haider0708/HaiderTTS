import json
import sys
from pathlib import Path

from scripts.audit_pipeline import (
    ArtifactSpec,
    AuditRecorder,
    PhaseStatus,
    transfer_checkpoint_audit_command,
    transfer_checkpoint_download_command,
    validate_artifacts,
)


def test_audit_recorder_writes_jsonl_and_markdown(tmp_path):
    recorder = AuditRecorder(tmp_path / "audit")

    result = recorder.record_phase(
        name="seed_fetch",
        status=PhaseStatus.PASSED,
        command="python -m scripts.fetch_seed_source --output-dir downloads/seed",
        artifacts=["downloads/seed/tunsi_english_data.csv"],
        stdout="downloaded",
    )
    recorder.write_markdown(tmp_path / "full_audit.md")

    payload = json.loads((tmp_path / "audit" / "audit.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert payload["name"] == "seed_fetch"
    assert payload["status"] == "PASSED"
    assert payload["command"].startswith("python -m scripts.fetch_seed_source")
    assert result.artifacts == ["downloads/seed/tunsi_english_data.csv"]
    markdown = (tmp_path / "full_audit.md").read_text(encoding="utf-8")
    assert "| seed_fetch | PASSED |" in markdown


def test_audit_recorder_records_blocker_details(tmp_path):
    recorder = AuditRecorder(tmp_path / "audit")

    recorder.record_phase(
        name="real_scrape",
        status=PhaseStatus.BLOCKED_EXTERNAL,
        command="python -m scripts.recreate_legacy_pipeline --sample-limit 3",
        blocker="Derja.Ninja returned 503 for https://derja.ninja/search?search=...",
        stderr="HTTP 503",
    )

    payload = json.loads((tmp_path / "audit" / "audit.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert payload["blocker"].startswith("Derja.Ninja returned 503")
    assert payload["status"] == "BLOCKED_EXTERNAL"


def test_validate_artifacts_reports_missing_and_present_files(tmp_path):
    present = tmp_path / "present.txt"
    present.write_text("ok", encoding="utf-8")
    specs = [
        ArtifactSpec("present", present),
        ArtifactSpec("missing", tmp_path / "missing.txt"),
    ]

    report = validate_artifacts(specs)

    assert report["present"]["exists"] is True
    assert report["missing"]["exists"] is False


def test_run_command_records_timeout_without_crashing(tmp_path):
    recorder = AuditRecorder(tmp_path / "audit")

    result = recorder.run_command(
        "slow_phase",
        [sys.executable, "-c", "import time; time.sleep(5)"],
        timeout=1,
    )

    assert result.status == PhaseStatus.FAILED
    assert "timed out" in result.stderr.lower()
    log_file = Path(result.metadata["log_file"])
    assert log_file.exists()
    assert "slow_phase" in log_file.name


def test_transfer_audit_commands_use_tacotron2_pretrained_model():
    download = transfer_checkpoint_download_command()
    audit = transfer_checkpoint_audit_command()

    assert "--model" in download
    assert download[download.index("--model") + 1] == "tacotron2_ljspeech"
    assert "--expected-tts" in audit
    assert audit[audit.index("--expected-tts") + 1] == "tacotron2"

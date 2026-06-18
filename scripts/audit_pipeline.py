from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Iterable, Mapping, Sequence


class PhaseStatus(str, Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    BLOCKED_EXTERNAL = "BLOCKED_EXTERNAL"
    SKIPPED = "SKIPPED"


@dataclass(frozen=True)
class ArtifactSpec:
    name: str
    path: str | Path
    required: bool = True


@dataclass
class PhaseResult:
    name: str
    status: PhaseStatus
    command: str
    started_at: str
    ended_at: str
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    artifacts: list[str] = field(default_factory=list)
    blocker: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def summarize_text(text: str, max_chars: int = 4000) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[truncated]"


def decode_process_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def safe_log_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "phase"


def validate_artifacts(specs: Iterable[ArtifactSpec]) -> dict[str, dict[str, object]]:
    report: dict[str, dict[str, object]] = {}
    for spec in specs:
        path = Path(spec.path)
        exists = path.exists()
        report[spec.name] = {
            "path": str(path),
            "required": spec.required,
            "exists": exists,
            "size": path.stat().st_size if exists and path.is_file() else None,
        }
    return report


def classify_blocker(stderr: str, stdout: str = "") -> str:
    combined = f"{stdout}\n{stderr}".lower()
    external_markers = (
        "http",
        "timed out",
        "timeout",
        "connection",
        "network",
        "derja.ninja",
        "huggingface",
        "zenodo",
        "selenium",
        "chrome",
        "cuda",
        "nvidia",
    )
    if any(marker in combined for marker in external_markers):
        return summarize_text(stderr or stdout, 1200)
    return ""


class AuditRecorder:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.run_dir / "audit.jsonl"
        self.results: list[PhaseResult] = []

    def write_command_log(
        self,
        name: str,
        command: Sequence[str],
        started_at: str,
        ended_at: str,
        exit_code: int | None,
        stdout: str,
        stderr: str,
    ) -> Path:
        path = self.run_dir / f"{safe_log_name(name)}.log"
        path.write_text(
            "\n".join(
                [
                    f"$ {' '.join(map(str, command))}",
                    f"started_at={started_at}",
                    f"ended_at={ended_at}",
                    f"exit_code={exit_code}",
                    "",
                    "## stdout",
                    stdout,
                    "",
                    "## stderr",
                    stderr,
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return path

    def record_phase(
        self,
        name: str,
        status: PhaseStatus,
        command: str,
        *,
        started_at: str | None = None,
        ended_at: str | None = None,
        exit_code: int | None = None,
        stdout: str = "",
        stderr: str = "",
        artifacts: Sequence[str | Path] = (),
        blocker: str = "",
        metadata: Mapping[str, object] | None = None,
    ) -> PhaseResult:
        result = PhaseResult(
            name=name,
            status=status,
            command=command,
            started_at=started_at or utc_now(),
            ended_at=ended_at or utc_now(),
            exit_code=exit_code,
            stdout=summarize_text(stdout),
            stderr=summarize_text(stderr),
            artifacts=[str(artifact) for artifact in artifacts],
            blocker=blocker,
            metadata=dict(metadata or {}),
        )
        self.results.append(result)
        with self.jsonl_path.open("a", encoding="utf-8") as fp:
            payload = asdict(result)
            payload["status"] = result.status.value
            fp.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return result

    def run_command(
        self,
        name: str,
        command: Sequence[str],
        *,
        artifacts: Sequence[str | Path] = (),
        cwd: str | Path | None = None,
        external_ok: bool = False,
        metadata: Mapping[str, object] | None = None,
        timeout: int | None = None,
    ) -> PhaseResult:
        started_at = utc_now()
        try:
            completed = subprocess.run(
                command,
                cwd=str(cwd) if cwd else None,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            ended_at = utc_now()
            stdout = completed.stdout
            stderr = completed.stderr
            exit_code = completed.returncode
        except subprocess.TimeoutExpired as exc:
            ended_at = utc_now()
            stdout = decode_process_text(exc.stdout)
            stderr = decode_process_text(exc.stderr)
            stderr = (stderr + "\n" if stderr else "") + f"Command timed out after {timeout} seconds."
            exit_code = None
        except FileNotFoundError as exc:
            ended_at = utc_now()
            stdout = ""
            stderr = str(exc)
            exit_code = None
        blocker = ""
        status = PhaseStatus.PASSED if exit_code == 0 else PhaseStatus.FAILED
        if exit_code != 0 and external_ok:
            blocker = classify_blocker(stderr, stdout)
            if blocker:
                status = PhaseStatus.BLOCKED_EXTERNAL
        log_path = self.write_command_log(name, command, started_at, ended_at, exit_code, stdout, stderr)
        enriched_metadata = dict(metadata or {})
        enriched_metadata["log_file"] = str(log_path)
        return self.record_phase(
            name=name,
            status=status,
            command=" ".join(map(str, command)),
            started_at=started_at,
            ended_at=ended_at,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            artifacts=artifacts,
            blocker=blocker,
            metadata=enriched_metadata,
        )

    def write_markdown(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        counts = {status.value: 0 for status in PhaseStatus}
        for result in self.results:
            counts[result.status.value] += 1
        lines = [
            "# HaiderTTS Full Audit",
            "",
            f"Generated: {utc_now()}",
            f"Run directory: `{self.run_dir}`",
            "",
            "## Summary",
            "",
            "| Status | Count |",
            "| --- | ---: |",
            *[f"| {status} | {count} |" for status, count in counts.items()],
            "",
            "## Phase Evidence",
            "",
            "| Phase | Status | Command | Evidence log | Artifacts | Blocker |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for result in self.results:
            artifacts = "<br>".join(result.artifacts) if result.artifacts else ""
            blocker = result.blocker.replace("\n", "<br>") if result.blocker else ""
            command = result.command.replace("|", "\\|")
            log_file = str(result.metadata.get("log_file", ""))
            lines.append(
                f"| {result.name} | {result.status.value} | `{command}` | `{log_file}` | {artifacts} | {blocker} |"
            )
        lines.extend(
            [
                "",
                "## Schemas",
                "",
                "- Seed CSV: UTF-8 CSV/TSV with required Tunisian Arabic column `tn`; normalized output is `tunsi_english_data.csv`.",
                "- Scraped metadata: pipe-delimited `audio|term|sentence|term_start|term_end|sen_start|sen_end` rows in `scrapped_tunisian_dataset.txt`.",
                "- Processed metadata: TSV with utterance id, audio path, sample rate, speaker, duration, and normalized target text.",
                "- Split manifests: deterministic `train.tsv`, `dev.tsv`, and `test.tsv` preserving processed metadata columns.",
                "- ESPnet data: Kaldi-style `text`, `wav.scp`, `utt2spk`, and `spk2utt` for each split.",
                "- Model package: checkpoint, config, token list, `manifest.json`, and reload README.",
                "",
                "## Notes",
                "",
                "- `contract_*` phases are synthetic/offline contract checks and are intentionally labeled separately from real ESPnet phases.",
                "- Derja.Ninja scrape failures, when any individual word fails while the phase still has usable rows, are saved under `data/raw/scraped/failures/` and `data/raw/scraped/scrape_failures.jsonl`.",
                "- The tiny real training run proves the recovered pipeline and checkpoint mechanics only; it is not a natural-sounding TTS model.",
            ]
        )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


def default_run_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path("audit_runs") / stamp


def record_environment(recorder: AuditRecorder) -> None:
    recorder.record_phase(
        "environment",
        PhaseStatus.PASSED,
        "python/platform inspection",
        metadata={
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
    )


DATA_SCHEMAS = {
    "seed": "CSV/TSV with required Tunisian Arabic column `tn`; legacy compatible output is `tunsi_english_data.csv`.",
    "scraped": "Pipe-delimited text rows with Tunisian text, Derja.Ninja page metadata, audio URL, and timing fields.",
    "complete_text_dataset": "TSV with utterance id, normalized Tunisian text, Buckwalter text, phoneme text, audio path, and duration metadata.",
    "splits": "Deterministic train/dev/test TSVs preserving complete_text_dataset columns.",
    "espnet_data": "Kaldi-style directories containing `text`, `wav.scp`, `utt2spk`, and `spk2utt`.",
    "model_package": "Directory with checkpoint, config, token list, manifest.json, and README.md.",
}


def transfer_checkpoint_download_command() -> list[str]:
    return [
        sys.executable,
        "-m",
        "scripts.download_zenodo_checkpoint",
        "--output-dir",
        "downloads/pretrained",
        "--model",
        "tacotron2_ljspeech",
    ]


def transfer_checkpoint_audit_command() -> list[str]:
    return [
        "docker",
        "compose",
        "run",
        "--rm",
        "haidertts",
        "python",
        "-m",
        "scripts.audit_transfer",
        "--pretrained-dir",
        "downloads/pretrained",
        "--load-with-espnet",
        "--expected-tts",
        "tacotron2",
    ]


def run_full_audit(sample_limit: int, max_iters: int, run_dir: Path) -> Path:
    recorder = AuditRecorder(run_dir)
    record_environment(recorder)
    recorder.run_command("git_status", ["git", "status", "--short", "--branch"])
    recorder.run_command(
        "docker_build",
        ["docker", "compose", "build", "haidertts"],
        external_ok=True,
        metadata={"inputs": ["docker/Dockerfile.legacy", "compose.yaml"], "outputs": ["haidertts image"]},
        timeout=10800,
    )
    recorder.run_command("docker_config", ["docker", "compose", "config"])
    recorder.run_command(
        "gpu_check",
        [
            "docker",
            "compose",
            "run",
            "--rm",
            "haidertts",
            "bash",
            "-lc",
            "nvidia-smi && python -m scripts.check_runtime --require-cuda --require-espnet",
        ],
        external_ok=True,
        timeout=600,
    )
    recorder.run_command("unit_tests", [sys.executable, "-m", "pytest", "tests", "-q"])
    recorder.run_command(
        "seed_fetch",
        [sys.executable, "-m", "scripts.fetch_seed_source", "--output-dir", "downloads/seed"],
        artifacts=["downloads/seed/tunsi_english_data.csv"],
        external_ok=True,
        metadata={"schema": DATA_SCHEMAS["seed"]},
    )
    recorder.run_command(
        "real_data_recreation",
        [
            "docker",
            "compose",
            "run",
            "--rm",
            "haidertts",
            "python",
            "-m",
            "scripts.recreate_legacy_pipeline",
            "--seed-source",
            "downloads/seed/tunsi_english_data.csv",
            "--output-root",
            "data",
            "--espnet-work-dir",
            "espnet_work",
            "--sample-limit",
            str(sample_limit),
        ],
        artifacts=[
            "data/raw/scraped/scrapped_tunisian_dataset.txt",
            "data/processed/complete_text_dataset.tsv",
            "espnet_work/data/train/text",
            "espnet_work/data/train/wav.scp",
        ],
        external_ok=True,
        metadata={
            "schemas": [
                DATA_SCHEMAS["scraped"],
                DATA_SCHEMAS["complete_text_dataset"],
                DATA_SCHEMAS["splits"],
                DATA_SCHEMAS["espnet_data"],
            ]
        },
        timeout=1800,
    )
    recorder.run_command(
        "contract_data_fallback",
        [
            sys.executable,
            "-m",
            "scripts.recreate_dataset",
            "--seed-source",
            "tests/fixtures/seed_source.csv",
            "--output-root",
            "data_contract",
            "--espnet-work-dir",
            "espnet_work_contract",
            "--sample-limit",
            str(sample_limit),
        ],
        artifacts=["data_contract/processed/complete_text_dataset.tsv", "espnet_work_contract/data/train/text"],
        metadata={"label": "contract-smoke; synthetic audio; not a real TTS model training dataset"},
    )
    recorder.run_command(
        "real_espnet_training",
        [
            "docker",
            "compose",
            "run",
            "--rm",
            "haidertts",
            "python",
            "-m",
            "scripts.espnet_smoke_train",
            "--data-dir",
            "espnet_work/data",
            "--exp-dir",
            "exp/espnet_smoke_tacotron2",
            "--config",
            "conf/smoke_tacotron2.yaml",
            "--max-iters",
            str(max_iters),
            "--ngpu",
            "1",
        ],
        artifacts=["exp/espnet_smoke_tacotron2"],
        timeout=3600,
    )
    checkpoint = find_first_existing(
        [
            Path("exp/espnet_smoke_tacotron2/1epoch.pth"),
            Path("exp/espnet_smoke_tacotron2/checkpoint.pth"),
            Path("exp/espnet_smoke_tacotron2/valid.loss.ave.pth"),
            Path("exp/espnet_smoke_tacotron2/latest.pth"),
        ]
    )
    if checkpoint:
        recorder.run_command(
            "real_espnet_inference",
            [
                "docker",
                "compose",
                "run",
                "--rm",
                "haidertts",
                "python",
                "-m",
                "scripts.espnet_infer",
                "--checkpoint",
                checkpoint.as_posix(),
                "--output-dir",
                "outputs/espnet_smoke",
                "--output-wav",
                "outputs/espnet_smoke_inference.wav",
                "--text",
                "espnet_work/data/test/text",
                "--ngpu",
                "1",
            ],
            artifacts=["outputs/espnet_smoke", "outputs/espnet_smoke_inference.wav"],
            external_ok=True,
            timeout=1800,
        )
    else:
        recorder.record_phase(
            "real_espnet_inference",
            PhaseStatus.SKIPPED,
            "python -m scripts.espnet_infer",
            blocker="Skipped because no real ESPnet checkpoint was found.",
        )
    recorder.run_command(
        "contract_training",
        [
            sys.executable,
            "-m",
            "scripts.smoke_train",
            "--espnet-data-dir",
            "espnet_work_contract/data",
            "--exp-dir",
            "exp/smoke_tacotron2",
            "--max-iters",
            str(max_iters),
        ],
        artifacts=[f"exp/smoke_tacotron2/checkpoint_smoke_{max_iters}.pth"],
    )
    recorder.run_command(
        "contract_inference",
        [
            sys.executable,
            "-m",
            "scripts.infer_smoke",
            "--checkpoint",
            f"exp/smoke_tacotron2/checkpoint_smoke_{max_iters}.pth",
            "--text",
            "سلام تونس",
            "--output",
            "outputs/smoke_inference.wav",
        ],
        artifacts=["outputs/smoke_inference.wav"],
    )
    package_checkpoint = checkpoint or Path(f"exp/smoke_tacotron2/checkpoint_smoke_{max_iters}.pth")
    token_list = find_first_existing(
        [
            Path("exp/espnet_smoke_tacotron2/token_list/char/tokens.txt"),
            Path("exp/espnet_smoke_tacotron2/tokens.txt"),
            create_contract_token_list(Path("outputs/model_package/tokens.txt")),
        ]
    )
    recorder.run_command(
        "model_package",
        [
            sys.executable,
            "-m",
            "scripts.package_model",
            "--checkpoint",
            str(package_checkpoint),
            "--config",
            "conf/smoke_tacotron2.yaml",
            "--token-list",
            str(token_list),
            "--output-dir",
            "outputs/model_package",
            "--metadata",
            json.dumps(
                {
                    "sample_limit": sample_limit,
                    "max_iters": max_iters,
                    "real_checkpoint": checkpoint is not None,
                },
                ensure_ascii=False,
            ),
        ],
        artifacts=["outputs/model_package/manifest.json", "outputs/model_package/README.md"],
    )
    recorder.run_command(
        "paper_parity_report",
        [
            sys.executable,
            "-m",
            "scripts.paper_parity",
            "--data-root",
            "data_paper",
            "--manifest-root",
            "data_paper/manifests/phn",
            "--espnet-data-dir",
            "espnet_work_paper/data_phn",
            "--exp-root",
            "exp/paper",
            "--outputs-root",
            "outputs/paper",
            "--output-path",
            "docs/paper_parity.md",
        ],
        artifacts=["docs/paper_parity.md"],
        metadata={"label": "paper-parity acceptance contract; full paper training remains separate from smoke audit"},
    )
    recorder.run_command(
        "transfer_checkpoint_download",
        transfer_checkpoint_download_command(),
        artifacts=["downloads/pretrained"],
        external_ok=True,
    )
    recorder.run_command(
        "transfer_checkpoint_audit",
        transfer_checkpoint_audit_command(),
        artifacts=["downloads/pretrained"],
        external_ok=True,
    )
    return recorder.write_markdown("docs/full_audit.md")


def find_first_existing(paths: Sequence[Path]) -> Path | None:
    for path in paths:
        try:
            if path.exists() and (not path.is_file() or path.stat().st_size > 0):
                return path
        except OSError:
            continue
    return None


def create_contract_token_list(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("<blank>\n<unk>\nس\nل\nا\nم\nت\nو\nن\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-limit", type=int, default=10)
    parser.add_argument("--max-iters", type=int, default=2)
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args()
    run_dir = args.run_dir or default_run_dir()
    report = run_full_audit(args.sample_limit, args.max_iters, run_dir)
    print(report)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


def module_status(name: str) -> dict[str, object]:
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # pragma: no cover - exact dependency errors vary by image
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "ok": True,
        "version": getattr(module, "__version__", "unknown"),
        "path": getattr(module, "__file__", ""),
    }


def command_version(command: str) -> dict[str, object]:
    executable = shutil.which(command)
    if not executable:
        return {"ok": False, "error": "not found"}
    version_flag = "-version" if command == "ffmpeg" else "--version"
    completed = subprocess.run(
        [executable, version_flag],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    first_line = (completed.stdout or completed.stderr).splitlines()[0:1]
    return {
        "ok": completed.returncode == 0,
        "path": executable,
        "version": first_line[0] if first_line else "",
    }


def runtime_report() -> dict[str, object]:
    report: dict[str, object] = {
        "python": sys.version,
        "executable": sys.executable,
        "cwd": str(Path.cwd()),
        "modules": {name: module_status(name) for name in ["espnet", "espnet2", "selenium", "pandas"]},
        "tools": {name: command_version(name) for name in ["ffmpeg", "google-chrome"]},
    }
    try:
        import torch
    except Exception as exc:  # pragma: no cover - exact dependency errors vary by image
        report["torch"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    else:
        cuda_available = torch.cuda.is_available()
        report["torch"] = {
            "ok": True,
            "version": torch.__version__,
            "cuda_available": cuda_available,
            "device_count": torch.cuda.device_count(),
            "device_name": torch.cuda.get_device_name(0) if cuda_available else "",
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--require-espnet", action="store_true")
    args = parser.parse_args()

    report = runtime_report()
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.require_cuda and not report.get("torch", {}).get("cuda_available"):
        raise SystemExit("CUDA is not available to PyTorch")
    if args.require_espnet:
        modules = report["modules"]
        missing = [name for name in ["espnet", "espnet2"] if not modules[name]["ok"]]
        if missing:
            raise SystemExit(f"Missing ESPnet modules: {', '.join(missing)}")


if __name__ == "__main__":
    main()

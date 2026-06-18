from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EXCLUDED_DIRS = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    "audit_runs",
    "data",
    "data_contract",
    "data_paper",
    "downloads",
    "dump",
    "espnet_work",
    "espnet_work_contract",
    "espnet_work_paper",
    "exp",
    "outputs",
}

TEXT_SUFFIXES = {
    "",
    ".cfg",
    ".csv",
    ".dockerignore",
    ".env",
    ".gitignore",
    ".ini",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".tsv",
    ".txt",
    ".yaml",
    ".yml",
}

BANNED_TERMS = (
    "TunAr" + "TTS",
    "tun" + "artts",
    "Hay" + "darTTS",
    "hay" + "dartts",
    "Hay" + "dar",
    "Ely" + "adata",
    "ely" + "adata",
    "Lao" + "uirine",
    "Kam" + "moun",
    "BOU" + "GARES",
    "Bou" + "gares",
)


def _is_excluded(path: Path) -> bool:
    parts = set(path.relative_to(ROOT).parts)
    return bool(parts & EXCLUDED_DIRS)


def test_project_facing_identity_is_haidertts_only():
    hits: list[str] = []

    for path in ROOT.rglob("*"):
        if _is_excluded(path) or not path.is_file():
            continue
        if path.name == "test_rebrand_identity.py" or path.suffix not in TEXT_SUFFIXES:
            continue

        text = path.read_text(encoding="utf-8", errors="ignore")
        for term in BANNED_TERMS:
            if term in text:
                hits.append(f"{path.relative_to(ROOT)} contains {term!r}")

    assert not hits, "Old project identity references remain:\n" + "\n".join(hits)

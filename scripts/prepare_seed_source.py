import argparse
from pathlib import Path
from typing import Optional

import pandas as pd


LEGACY_SEED_FILENAME = "tunsi_english_data.csv"
TUNISIAN_COLUMN = "tn"
DEFAULT_COLUMN_CANDIDATES = (
    "tn",
    "tunisian",
    "derja",
    "darija",
    "tounsi",
    "arabic",
    "ar",
    "text",
)


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".tsv", ".tab"}:
        return pd.read_csv(path, sep="\t")
    if suffix == ".csv":
        return pd.read_csv(path)
    return pd.read_csv(path, sep=None, engine="python")


def _find_tunisian_column(df: pd.DataFrame, source_column: Optional[str]) -> str:
    if source_column:
        if source_column not in df.columns:
            raise ValueError(f"Column '{source_column}' was not found in source file")
        return source_column

    normalized = {str(column).strip().lower(): column for column in df.columns}
    for candidate in DEFAULT_COLUMN_CANDIDATES:
        if candidate in normalized:
            return normalized[candidate]

    columns = ", ".join(map(str, df.columns))
    raise ValueError(
        "No Tunisian text column found. Pass --source-column explicitly. "
        f"Available columns: {columns}"
    )


def normalize_seed_file(
    source: str | Path,
    output_dir: str | Path,
    source_column: Optional[str] = None,
    limit: Optional[int] = None,
) -> Path:
    source_path = Path(source)
    if not source_path.exists():
        raise FileNotFoundError(f"Seed source does not exist: {source_path}")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be a positive integer")

    df = _read_table(source_path)
    column = _find_tunisian_column(df, source_column)
    normalized = (
        df[[column]]
        .rename(columns={column: TUNISIAN_COLUMN})
        .dropna()
        .assign(tn=lambda data: data[TUNISIAN_COLUMN].astype(str).str.strip())
    )
    normalized = normalized[normalized[TUNISIAN_COLUMN] != ""].drop_duplicates()
    if limit is not None:
        normalized = normalized.head(limit)
    if normalized.empty:
        raise ValueError("Seed source did not contain any non-empty Tunisian text")

    output_path = Path(output_dir) / LEGACY_SEED_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", "-s", required=True, type=str)
    parser.add_argument("--output-dir", "-o", required=True, type=str)
    parser.add_argument("--source-column", "-c", type=str, default=None)
    parser.add_argument("--limit", "-n", type=int, default=None)
    args = parser.parse_args()
    output = normalize_seed_file(
        source=args.source,
        output_dir=args.output_dir,
        source_column=args.source_column,
        limit=args.limit,
    )
    print(output)


if __name__ == "__main__":
    main()

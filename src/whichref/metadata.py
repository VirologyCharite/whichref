from __future__ import annotations

import csv
from pathlib import Path


def _is_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def load_reference_metadata(
    path: Path,
) -> tuple[dict[str, dict[str, str]], list[str], dict[str, bool]]:
    """Load per-reference metadata from a TSV.

    The first column is the reference id (matching the FASTA/SAM name, i.e.
    up to the first space); every other header-named column is a metadata
    field. Returns (metadata, columns, is_numeric): `metadata` maps
    reference id -> {column: value}, `columns` lists the metadata column
    names in file order, and `is_numeric` says whether every non-empty
    value in that column parses as a number.
    """
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames:
            raise ValueError(f"empty reference metadata file: {path}")
        id_column, *columns = reader.fieldnames
        metadata: dict[str, dict[str, str]] = {
            row[id_column]: {column: row.get(column) or "" for column in columns}
            for row in reader
        }

    is_numeric = {
        column: all(
            _is_number(entry[column]) for entry in metadata.values() if entry[column]
        )
        for column in columns
    }
    return metadata, columns, is_numeric

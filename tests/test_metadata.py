from __future__ import annotations

from pathlib import Path

import pytest

from whichref.metadata import load_reference_metadata


def test_load_reference_metadata(tmp_path: Path) -> None:
    path = tmp_path / "metadata.tsv"
    path.write_text(
        "id\tspecies\tgenome_size\n"
        "refA\tE. coli\t4600000\n"
        "refB\tS. aureus\t2800000\n"
    )

    metadata, columns, is_numeric = load_reference_metadata(path)

    assert columns == ["species", "genome_size"]
    assert metadata == {
        "refA": {"species": "E. coli", "genome_size": "4600000"},
        "refB": {"species": "S. aureus", "genome_size": "2800000"},
    }
    assert is_numeric == {"species": False, "genome_size": True}


def test_load_reference_metadata_blank_values_do_not_block_numeric(
    tmp_path: Path,
) -> None:
    path = tmp_path / "metadata.tsv"
    path.write_text("id\tcount\nrefA\t5\nrefB\t\n")

    metadata, columns, is_numeric = load_reference_metadata(path)

    assert metadata["refA"]["count"] == "5"
    assert metadata["refB"]["count"] == ""
    assert is_numeric == {"count": True}


def test_load_reference_metadata_mixed_column_is_not_numeric(tmp_path: Path) -> None:
    path = tmp_path / "metadata.tsv"
    path.write_text("id\tnote\nrefA\t5\nrefB\tunknown\n")

    _metadata, _columns, is_numeric = load_reference_metadata(path)

    assert is_numeric == {"note": False}


def test_load_reference_metadata_empty_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "metadata.tsv"
    path.write_text("")
    with pytest.raises(ValueError, match="empty reference metadata file"):
        load_reference_metadata(path)

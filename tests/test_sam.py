from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from whichref.sam import (
    AlignmentRow,
    cigar_ref_span,
    count_header_references,
    mate_number,
    parse_optional_fields,
    rows_from_bowtie2_sam,
    rows_from_bwa_mem_sam,
    write_assignments_parquet,
)

HEADER = "@HD\tVN:1.6\tSO:unsorted\n"


def test_count_header_references(tmp_path: Path) -> None:
    sam_path = tmp_path / "test.sam"
    sam_path.write_text(
        "@HD\tVN:1.6\tSO:unsorted\n"
        "@SQ\tSN:refA\tLN:100\n"
        "@SQ\tSN:refB\tLN:200\n"
        "@SQ\tSN:refC\tLN:300\n"
        "read1\t0\trefA\t10\t255\t50M\t*\t0\t0\tACGT\tIIII\tAS:i:50\n"
    )
    assert count_header_references(sam_path) == 3


@pytest.mark.parametrize(
    ("pos", "cigar", "expected"),
    [
        (10, "50M", (10, 59)),
        (10, "5S45M", (10, 54)),
        (10, "10M2D10M", (10, 31)),
        (10, "10M5I10M", (10, 29)),
    ],
)
def test_cigar_ref_span(pos: int, cigar: str, expected: tuple[int, int]) -> None:
    assert cigar_ref_span(pos, cigar) == expected


@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        (0, 1),
        (16, 1),
        (0x1 | 0x40, 1),
        (0x1 | 0x80, 2),
    ],
)
def test_mate_number(flag: int, expected: int) -> None:
    assert mate_number(flag) == expected


def test_parse_optional_fields() -> None:
    tags = parse_optional_fields(["AS:i:50", "XS:i:40", "MD:Z:50"])
    assert tags == {"AS": "50", "XS": "40", "MD": "50"}


def test_rows_from_bowtie2_sam(tmp_path: Path) -> None:
    sam_path = tmp_path / "bowtie2.sam"
    sam_path.write_text(
        HEADER
        + "read1\t0\trefA\t10\t255\t50M\t*\t0\t0\tACGT\tIIII\tAS:i:50\tXS:i:45\n"
        + "read1\t256\trefB\t20\t255\t50M\t*\t0\t0\tACGT\tIIII\tAS:i:45\n"
        + "read2\t4\t*\t0\t0\t*\t*\t0\t0\tACGT\tIIII\n"
    )
    rows = rows_from_bowtie2_sam(sam_path)
    assert rows == [
        AlignmentRow(
            read_id="read1",
            mate=1,
            reference="refA",
            score=50,
            ref_start=10,
            ref_end=59,
        ),
        AlignmentRow(
            read_id="read1",
            mate=1,
            reference="refB",
            score=45,
            ref_start=20,
            ref_end=69,
        ),
    ]


def test_rows_from_bwa_mem_sam(tmp_path: Path) -> None:
    sam_path = tmp_path / "bwa-mem.sam"
    sam_path.write_text(
        HEADER
        + "pair1\t97\trefB\t21\t0\t50M\t=\t101\t130\tACGT\tIIII\t"
        + "AS:i:50\tXB:Z:refA,+21,50M,0,50,0;\n"
    )
    rows = rows_from_bwa_mem_sam(sam_path)
    assert rows == [
        AlignmentRow(
            read_id="pair1",
            mate=1,
            reference="refB",
            score=50,
            ref_start=21,
            ref_end=70,
        ),
        AlignmentRow(
            read_id="pair1",
            mate=1,
            reference="refA",
            score=50,
            ref_start=21,
            ref_end=70,
        ),
    ]


def test_write_assignments_parquet(tmp_path: Path) -> None:
    rows = [
        AlignmentRow(
            read_id="read1", mate=1, reference="refA", score=50, ref_start=1, ref_end=50
        ),
    ]
    output_path = tmp_path / "out" / "bowtie2.parquet"
    write_assignments_parquet(rows, output_path)
    frame = pl.read_parquet(output_path)
    assert frame.to_dicts() == [
        {
            "read_id": "read1",
            "mate": 1,
            "reference": "refA",
            "score": 50,
            "ref_start": 1,
            "ref_end": 50,
        }
    ]

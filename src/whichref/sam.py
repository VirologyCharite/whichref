from __future__ import annotations

import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import polars as pl

FLAG_PAIRED = 0x1
FLAG_UNMAPPED = 0x4
FLAG_SECOND_IN_PAIR = 0x80

_CIGAR_OP_RE = re.compile(r"(\d+)([MIDNSHP=X])")
_REF_CONSUMING_OPS = frozenset("MDN=X")


@dataclass(frozen=True)
class AlignmentRow:
    read_id: str
    mate: int
    reference: str
    score: int
    ref_start: int
    ref_end: int


def cigar_ref_span(pos: int, cigar: str) -> tuple[int, int]:
    """Return the (start, end) reference span consumed by a CIGAR string."""
    length = sum(
        int(count)
        for count, op in _CIGAR_OP_RE.findall(cigar)
        if op in _REF_CONSUMING_OPS
    )
    return pos, pos + length - 1


def mate_number(flag: int) -> int:
    """Return 1 or 2 for a mate; unpaired reads are always mate 1."""
    if not flag & FLAG_PAIRED:
        return 1
    return 2 if flag & FLAG_SECOND_IN_PAIR else 1


def parse_optional_fields(fields: list[str]) -> dict[str, str]:
    tags: dict[str, str] = {}
    for field in fields:
        tag, _type, value = field.split(":", 2)
        tags[tag] = value
    return tags


def _header_lines(path: Path) -> Iterator[str]:
    """Yield header ('@'-prefixed) lines from a SAM text file or a BAM."""
    if path.suffix == ".bam":
        output = subprocess.run(
            ["samtools", "view", "-H", str(path)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        yield from output.splitlines()
        return
    with path.open() as handle:
        for line in handle:
            if not line.startswith("@"):
                break
            yield line.rstrip("\n")


def count_header_references(path: Path) -> int:
    """Count @SQ header lines (one per reference sequence in the index)."""
    return sum(1 for line in _header_lines(path) if line.startswith("@SQ"))


def read_header_reference_names(path: Path) -> list[str]:
    """Return every reference name (@SQ SN:) declared in the header."""
    names: list[str] = []
    for line in _header_lines(path):
        if not line.startswith("@SQ"):
            continue
        for field in line.split("\t")[1:]:
            if field.startswith("SN:"):
                names.append(field[3:])
                break
    return names


def read_header_reference_lengths(path: Path) -> dict[str, int]:
    """Return each reference's length (@SQ LN:) declared in the header."""
    lengths: dict[str, int] = {}
    for line in _header_lines(path):
        if not line.startswith("@SQ"):
            continue
        name: str | None = None
        length: int | None = None
        for field in line.split("\t")[1:]:
            if field.startswith("SN:"):
                name = field[3:]
            elif field.startswith("LN:"):
                length = int(field[3:])
        if name is not None and length is not None:
            lengths[name] = length
    return lengths


def iter_mapped_records(sam_path: Path) -> Iterator[tuple[list[str], int]]:
    with sam_path.open() as handle:
        for line in handle:
            if line.startswith("@"):
                continue
            fields = line.rstrip("\n").split("\t")
            flag = int(fields[1])
            if flag & FLAG_UNMAPPED:
                continue
            yield fields, flag


def rows_from_bowtie2_sam(sam_path: Path) -> list[AlignmentRow]:
    rows: list[AlignmentRow] = []
    for fields, flag in iter_mapped_records(sam_path):
        tags = parse_optional_fields(fields[11:])
        if "AS" not in tags:
            continue
        ref_start, ref_end = cigar_ref_span(int(fields[3]), fields[5])
        rows.append(
            AlignmentRow(
                read_id=fields[0],
                mate=mate_number(flag),
                reference=fields[2],
                score=int(tags["AS"]),
                ref_start=ref_start,
                ref_end=ref_end,
            )
        )
    return rows


def _parse_xb_entries(xb_value: str) -> Iterator[tuple[str, int, str, int]]:
    for entry in xb_value.strip(";").split(";"):
        if not entry:
            continue
        chrom, pos_field, cigar, _nm, score_field, _mapq = entry.split(",")
        pos = int(pos_field[1:]) if pos_field[0] in "+-" else int(pos_field)
        yield chrom, pos, cigar, int(score_field)


def rows_from_bwa_mem_sam(sam_path: Path) -> list[AlignmentRow]:
    rows: list[AlignmentRow] = []
    for fields, flag in iter_mapped_records(sam_path):
        qname = fields[0]
        mate = mate_number(flag)
        tags = parse_optional_fields(fields[11:])
        if "AS" in tags:
            ref_start, ref_end = cigar_ref_span(int(fields[3]), fields[5])
            rows.append(
                AlignmentRow(
                    read_id=qname,
                    mate=mate,
                    reference=fields[2],
                    score=int(tags["AS"]),
                    ref_start=ref_start,
                    ref_end=ref_end,
                )
            )
        xb_value = tags.get("XB")
        if xb_value:
            for chrom, pos, cigar, score in _parse_xb_entries(xb_value):
                ref_start, ref_end = cigar_ref_span(pos, cigar)
                rows.append(
                    AlignmentRow(
                        read_id=qname,
                        mate=mate,
                        reference=chrom,
                        score=score,
                        ref_start=ref_start,
                        ref_end=ref_end,
                    )
                )
    return rows


def write_assignments_parquet(rows: list[AlignmentRow], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame(
        {
            "read_id": [row.read_id for row in rows],
            "mate": pl.Series([row.mate for row in rows], dtype=pl.Int8),
            "reference": [row.reference for row in rows],
            "score": pl.Series([row.score for row in rows], dtype=pl.Int32),
            "ref_start": pl.Series([row.ref_start for row in rows], dtype=pl.Int64),
            "ref_end": pl.Series([row.ref_end for row in rows], dtype=pl.Int64),
        }
    )
    frame.write_parquet(output_path)

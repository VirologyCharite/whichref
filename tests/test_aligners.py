from __future__ import annotations

from pathlib import Path

import pytest

from whichref.aligners import ALIGNERS, DEFAULT_ALIGNERS
from whichref.aligners.bowtie2 import Bowtie2Aligner
from whichref.aligners.bwa import BwaMemAligner


@pytest.mark.parametrize("name", ["bowtie2", "bwa-mem", "bwa-mem2", "bwa-aln"])
def test_aligner_registered(name: str) -> None:
    assert name in ALIGNERS


def test_default_aligners() -> None:
    assert DEFAULT_ALIGNERS == ["bowtie2", "bwa-mem"]


def test_bowtie2_default_match_args() -> None:
    aligner = Bowtie2Aligner()
    assert aligner.default_match_args == ["--local", "--no-unal", "--all"]


def test_bowtie2_required_executables() -> None:
    aligner = Bowtie2Aligner()
    assert aligner.required_executables == ["bowtie2", "bowtie2-build"]


def test_bwa_mem_required_executables() -> None:
    assert BwaMemAligner().required_executables == ["bwa"]


def test_bwa_mem_default_match_args() -> None:
    assert BwaMemAligner().default_match_args == ["-h", "1000", "-u"]


@pytest.mark.parametrize(
    ("override", "threshold", "expected"),
    [
        (None, 0.9, ["-h", "1000", "-u", "-z", "0.9"]),
        (["-h", "20"], 0.5, ["-h", "20", "-z", "0.5"]),
    ],
)
def test_bwa_mem_resolve_match_args(
    override: list[str] | None, threshold: float, expected: list[str]
) -> None:
    assert BwaMemAligner().resolve_match_args(override, threshold) == expected


@pytest.mark.parametrize("name", ["bwa-mem2", "bwa-aln"])
def test_bwa_variants_not_yet_implemented(name: str, tmp_path: Path) -> None:
    aligner = ALIGNERS[name]()
    with pytest.raises(NotImplementedError):
        aligner.build_index(
            tmp_path / "ref.fasta",
            tmp_path / "index",
            [],
            1,
            tmp_path / "build.stdout",
            tmp_path / "build.stderr",
        )

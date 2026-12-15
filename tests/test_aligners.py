from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from whichref.aligners import ALIGNERS, DEFAULT_ALIGNERS
from whichref.aligners.base import Aligner
from whichref.aligners.bowtie2 import Bowtie2Aligner
from whichref.aligners.bwa import BwaMemAligner

requires_samtools = pytest.mark.skipif(
    shutil.which("samtools") is None, reason="samtools not installed"
)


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


def test_bwa_mem_align_command_without_read_group() -> None:
    args = BwaMemAligner().align_command(
        Path("idx"), Path("r1.fastq"), None, [], 1, None
    )
    assert "-R" not in args


def test_bwa_mem_align_command_with_read_group() -> None:
    args = BwaMemAligner().align_command(
        Path("idx"),
        Path("r1.fastq"),
        None,
        [],
        1,
        [("ID", "lane1"), ("SM", "sample1")],
    )
    assert "-R" in args
    rg_value = args[args.index("-R") + 1]
    assert rg_value == "@RG\\tID:lane1\\tSM:sample1"


def test_bowtie2_align_command_without_read_group() -> None:
    args = Bowtie2Aligner().align_command(
        Path("idx"), Path("r1.fastq"), None, [], 1, None
    )
    assert "--rg-id" not in args
    assert "--rg" not in args


def test_bowtie2_align_command_with_read_group() -> None:
    args = Bowtie2Aligner().align_command(
        Path("idx"),
        Path("r1.fastq"),
        None,
        [],
        1,
        [("ID", "lane1"), ("SM", "sample1")],
    )
    assert args[args.index("--rg-id") + 1] == "lane1"
    assert args[args.index("--rg") + 1] == "SM:sample1"


def test_bwa_mem_filters_unmapped_reads_on_the_fly() -> None:
    assert BwaMemAligner().output_filter_command == [
        "samtools",
        "view",
        "-h",
        "-F",
        "4",
    ]


def test_bowtie2_has_no_output_filter() -> None:
    # bowtie2 already drops unmapped reads itself, via --no-unal.
    assert Bowtie2Aligner().output_filter_command is None


def test_run_without_filter_writes_raw_output(tmp_path: Path) -> None:
    stdout_path = tmp_path / "out.txt"
    stderr_path = tmp_path / "err.txt"
    Aligner._run(["echo", "hello"], stdout_path, stderr_path)
    assert stdout_path.read_text() == "hello\n"


@requires_samtools
def test_run_with_filter_pipes_output_through_it(tmp_path: Path) -> None:
    sam_text = (
        "@HD\tVN:1.6\n"
        "@SQ\tSN:refA\tLN:100\n"
        "r1\t0\trefA\t10\t60\t10M\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\n"
        "r2\t4\t*\t0\t0\t*\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\n"
    )
    sam_path = tmp_path / "in.sam"
    sam_path.write_text(sam_text)
    stdout_path = tmp_path / "out.sam"
    stderr_path = tmp_path / "err.txt"

    Aligner._run(
        ["cat", str(sam_path)],
        stdout_path,
        stderr_path,
        filter_args=["samtools", "view", "-h", "-F", "4"],
    )

    output = stdout_path.read_text()
    assert "r1\t" in output
    assert "r2\t" not in output
    assert "@SQ\tSN:refA\tLN:100" in output


def test_run_raises_when_upstream_command_fails(tmp_path: Path) -> None:
    # The filter ("cat") succeeds even on the empty input it gets once the
    # failing upstream command's pipe closes, so this only passes if _run
    # checks the upstream's exit code itself rather than trusting the
    # filter's.
    stdout_path = tmp_path / "out.txt"
    stderr_path = tmp_path / "err.txt"
    with pytest.raises(subprocess.CalledProcessError):
        Aligner._run(
            ["sh", "-c", "exit 7"],
            stdout_path,
            stderr_path,
            filter_args=["cat"],
        )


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

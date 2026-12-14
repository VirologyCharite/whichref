from __future__ import annotations

import random
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

from whichref.cli.align import run_align
from whichref.cli.main import build_parser

requires_bowtie2 = pytest.mark.skipif(
    shutil.which("bowtie2") is None or shutil.which("bowtie2-build") is None,
    reason="bowtie2 not installed",
)
requires_bwa = pytest.mark.skipif(
    shutil.which("bwa") is None, reason="bwa not installed"
)


@pytest.fixture
def reference_and_reads(tmp_path: Path) -> tuple[Path, Path]:
    reference = tmp_path / "ref.fasta"
    reference.write_text(">seq1\nACGT\n")
    reads1 = tmp_path / "reads.fastq"
    reads1.write_text("@r1\nACGT\n+\n!!!!\n")
    return reference, reads1


def test_requires_reference_reads_and_working_dir() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["align"])


@pytest.mark.parametrize(
    ("aligners_arg", "expected"),
    [
        (None, ["bowtie2", "bwa-mem"]),
        ("bowtie2,bwa-mem2", ["bowtie2", "bwa-mem2"]),
        ("bwa-aln", ["bwa-aln"]),
    ],
)
def test_aligners_parsing(
    reference_and_reads: tuple[Path, Path],
    tmp_path: Path,
    aligners_arg: str | None,
    expected: list[str],
) -> None:
    reference, reads1 = reference_and_reads
    argv = [
        "align",
        "--reference",
        str(reference),
        "--reads1",
        str(reads1),
        "--working-dir",
        str(tmp_path / "out"),
    ]
    if aligners_arg is not None:
        argv += ["--aligners", aligners_arg]
    args = build_parser().parse_args(argv)
    assert args.aligners == expected


def test_unknown_aligner_rejected(
    reference_and_reads: tuple[Path, Path], tmp_path: Path
) -> None:
    reference, reads1 = reference_and_reads
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "align",
                "--reference",
                str(reference),
                "--reads1",
                str(reads1),
                "--working-dir",
                str(tmp_path / "out"),
                "--aligners",
                "not-a-real-aligner",
            ]
        )


def test_missing_reference_file_rejected(
    reference_and_reads: tuple[Path, Path], tmp_path: Path
) -> None:
    _, reads1 = reference_and_reads
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "align",
                "--reference",
                str(tmp_path / "does-not-exist.fasta"),
                "--reads1",
                str(reads1),
                "--working-dir",
                str(tmp_path / "out"),
            ]
        )


def test_bowtie2_match_args_parsed_as_list(
    reference_and_reads: tuple[Path, Path], tmp_path: Path
) -> None:
    reference, reads1 = reference_and_reads
    args = build_parser().parse_args(
        [
            "align",
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--working-dir",
            str(tmp_path / "out"),
            "--bowtie2-match-args",
            "--local -p 4",
        ]
    )
    assert args.bowtie2_match_args == ["--local", "-p", "4"]


def test_default_threads_and_threshold(
    reference_and_reads: tuple[Path, Path], tmp_path: Path
) -> None:
    reference, reads1 = reference_and_reads
    args = build_parser().parse_args(
        [
            "align",
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--working-dir",
            str(tmp_path / "out"),
        ]
    )
    assert args.threads == 1
    assert args.bwa_mem_threshold == 0.9


@pytest.mark.parametrize("threads", [-2, 0, 4])
def test_threads_parsing(
    reference_and_reads: tuple[Path, Path], tmp_path: Path, threads: int
) -> None:
    reference, reads1 = reference_and_reads
    args = build_parser().parse_args(
        [
            "align",
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--working-dir",
            str(tmp_path / "out"),
            "--threads",
            str(threads),
        ]
    )
    assert args.threads == threads


@pytest.mark.parametrize("value", ["0.1", "1.5", "not-a-number"])
def test_invalid_threshold_rejected(
    reference_and_reads: tuple[Path, Path], tmp_path: Path, value: str
) -> None:
    reference, reads1 = reference_and_reads
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "align",
                "--reference",
                str(reference),
                "--reads1",
                str(reads1),
                "--working-dir",
                str(tmp_path / "out"),
                "--bwa-mem-threshold",
                value,
            ]
        )


@pytest.mark.parametrize("value", ["0.11", "1.0"])
def test_valid_threshold_boundaries_accepted(
    reference_and_reads: tuple[Path, Path], tmp_path: Path, value: str
) -> None:
    reference, reads1 = reference_and_reads
    args = build_parser().parse_args(
        [
            "align",
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--working-dir",
            str(tmp_path / "out"),
            "--bwa-mem-threshold",
            value,
        ]
    )
    assert args.bwa_mem_threshold == float(value)


def test_dry_run_default_false(
    reference_and_reads: tuple[Path, Path], tmp_path: Path
) -> None:
    reference, reads1 = reference_and_reads
    args = build_parser().parse_args(
        [
            "align",
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--working-dir",
            str(tmp_path / "out"),
        ]
    )
    assert args.dry_run is False


@pytest.mark.parametrize("flag", ["-n", "--dry-run"])
def test_dry_run_flag_parsed(
    reference_and_reads: tuple[Path, Path], tmp_path: Path, flag: str
) -> None:
    reference, reads1 = reference_and_reads
    args = build_parser().parse_args(
        [
            "align",
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--working-dir",
            str(tmp_path / "out"),
            flag,
        ]
    )
    assert args.dry_run is True


def test_dry_run_prints_commands_without_creating_working_dir(
    reference_and_reads: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reference, reads1 = reference_and_reads
    working_dir = tmp_path / "out"
    args = build_parser().parse_args(
        [
            "align",
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--working-dir",
            str(working_dir),
            "--aligners",
            "bowtie2",
            "--dry-run",
        ]
    )
    run_align(args)

    output = capsys.readouterr().out
    assert "bowtie2:" in output
    assert "bowtie2-build" in output
    assert "-x" in output
    assert str(reads1) in output
    assert not working_dir.exists()


def test_bwa_mem_threshold_override(
    reference_and_reads: tuple[Path, Path], tmp_path: Path
) -> None:
    reference, reads1 = reference_and_reads
    args = build_parser().parse_args(
        [
            "align",
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--working-dir",
            str(tmp_path / "out"),
            "--bwa-mem-threshold",
            "0.5",
        ]
    )
    assert args.bwa_mem_threshold == 0.5


def test_bwa_index_and_match_args_parsed(
    reference_and_reads: tuple[Path, Path], tmp_path: Path
) -> None:
    # Values starting with "-h" must use "--flag=value" syntax: argparse's
    # own option-matching otherwise mistakes "-h ..." for the built-in
    # "-h"/"--help" flag rather than a plain value.
    reference, reads1 = reference_and_reads
    args = build_parser().parse_args(
        [
            "align",
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--working-dir",
            str(tmp_path / "out"),
            "--bwa-index-args",
            "-a bwtsw",
            "--bwa-mem-match-args=-h 20 -u",
        ]
    )
    assert args.bwa_index_args == ["-a", "bwtsw"]
    assert args.bwa_mem_match_args == ["-h", "20", "-u"]


@requires_bowtie2
@requires_bwa
def test_run_align_writes_html_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = random.Random(7)
    reference_seq = "".join(rng.choice("ACGT") for _ in range(200))
    read_seq = reference_seq[20:70]

    reference = tmp_path / "ref.fasta"
    reference.write_text(f">refA\n{reference_seq}\n")
    reads1 = tmp_path / "reads.fastq"
    reads1.write_text(f"@read1\n{read_seq}\n+\n{'I' * len(read_seq)}\n")

    working_dir = tmp_path / "out"
    argv = [
        "align",
        "--reference",
        str(reference),
        "--reads1",
        str(reads1),
        "--working-dir",
        str(working_dir),
    ]
    args = build_parser().parse_args(argv)
    monkeypatch.setattr(sys, "argv", ["whichref", *argv])
    run_align(args)

    output = capsys.readouterr().out
    assert "bowtie2: " in output
    assert "bwa-mem: " in output

    report_path = working_dir / "alignments" / "index.html"
    assert report_path.is_file()
    report_html = report_path.read_text()
    assert "bowtie2" in report_html
    assert "bwa-mem" in report_html

    params_path = working_dir / "alignments" / "params.toml"
    assert params_path.is_file()
    with params_path.open("rb") as handle:
        document = tomllib.load(handle)
    assert document["command"] == f"whichref {' '.join(argv)}"
    assert document["parameters"]["reference"] == str(reference)
    assert document["parameters"]["reads1"] == str(reads1)
    assert document["parameters"]["bwa_mem_threshold"] == 0.9

    timing = document["timing"]
    assert timing["started_at"] <= timing["finished_at"]
    assert timing["elapsed_seconds"] >= 0
    expected_elapsed = (timing["finished_at"] - timing["started_at"]).total_seconds()
    assert timing["elapsed_seconds"] == pytest.approx(expected_elapsed)

from __future__ import annotations

from pathlib import Path

import pytest

from whichref.cli.main import build_parser


def test_version_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--version"])
    assert exc_info.value.code == 0


@pytest.fixture
def reference_and_reads(tmp_path: Path) -> tuple[Path, Path]:
    reference = tmp_path / "ref.fasta"
    reference.write_text(">seq1\nACGT\n")
    reads1 = tmp_path / "reads.fastq"
    reads1.write_text("@r1\nACGT\n+\n!!!!\n")
    return reference, reads1


def test_requires_reference_reads_and_output_dir() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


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
        "--reference",
        str(reference),
        "--reads1",
        str(reads1),
        "--output-dir",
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
                "--reference",
                str(reference),
                "--reads1",
                str(reads1),
                "--output-dir",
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
                "--reference",
                str(tmp_path / "does-not-exist.fasta"),
                "--reads1",
                str(reads1),
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )


def test_bowtie2_match_args_parsed_as_list(
    reference_and_reads: tuple[Path, Path], tmp_path: Path
) -> None:
    reference, reads1 = reference_and_reads
    args = build_parser().parse_args(
        [
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--output-dir",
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
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert args.threads == 1
    assert args.threshold == 0.9
    assert args.bwa_mem_threshold is None


@pytest.mark.parametrize("threads", [-2, 0, 4])
def test_threads_parsing(
    reference_and_reads: tuple[Path, Path], tmp_path: Path, threads: int
) -> None:
    reference, reads1 = reference_and_reads
    args = build_parser().parse_args(
        [
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--output-dir",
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
                "--reference",
                str(reference),
                "--reads1",
                str(reads1),
                "--output-dir",
                str(tmp_path / "out"),
                "--threshold",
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
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--output-dir",
            str(tmp_path / "out"),
            "--threshold",
            value,
        ]
    )
    assert args.threshold == float(value)


def test_bwa_mem_threshold_override(
    reference_and_reads: tuple[Path, Path], tmp_path: Path
) -> None:
    reference, reads1 = reference_and_reads
    args = build_parser().parse_args(
        [
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--output-dir",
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
            "--reference",
            str(reference),
            "--reads1",
            str(reads1),
            "--output-dir",
            str(tmp_path / "out"),
            "--bwa-index-args",
            "-a bwtsw",
            "--bwa-mem-match-args=-h 20 -u",
        ]
    )
    assert args.bwa_index_args == ["-a", "bwtsw"]
    assert args.bwa_mem_match_args == ["-h", "20", "-u"]

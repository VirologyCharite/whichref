from __future__ import annotations

from pathlib import Path

import pytest

from whichref.cli.align import run_align
from whichref.cli.cluster import run_cluster
from whichref.cli.main import build_parser


def test_version_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--version"])
    assert exc_info.value.code == 0


def test_requires_a_subcommand() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_unknown_subcommand_rejected() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["not-a-real-subcommand"])


def test_align_subcommand_dispatches_to_run_align(tmp_path: Path) -> None:
    reference = tmp_path / "ref.fasta"
    reference.write_text(">seq1\nACGT\n")
    reads1 = tmp_path / "reads.fastq"
    reads1.write_text("@r1\nACGT\n+\n!!!!\n")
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
    assert args.func is run_align


def test_cluster_subcommand_dispatches_to_run_cluster(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["cluster", "--working-dir", str(tmp_path / "out")]
    )
    assert args.func is run_cluster

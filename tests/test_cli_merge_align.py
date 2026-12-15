from __future__ import annotations

import random
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

from whichref.cli.main import build_parser
from whichref.cli.merge_align import run_merge_align
from whichref.pipeline import ReadsUnit, align_units, build_indexes

requires_bowtie2 = pytest.mark.skipif(
    shutil.which("bowtie2") is None or shutil.which("bowtie2-build") is None,
    reason="bowtie2 not installed",
)
requires_bwa = pytest.mark.skipif(
    shutil.which("bwa") is None, reason="bwa not installed"
)
requires_samtools = pytest.mark.skipif(
    shutil.which("samtools") is None, reason="samtools not installed"
)


def test_requires_working_dir() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["merge-align"])


def test_default_aligners_is_none(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["merge-align", "--working-dir", str(tmp_path / "out")]
    )
    assert args.aligners is None


def test_force_flag_default_false(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["merge-align", "--working-dir", str(tmp_path / "out")]
    )
    assert args.force is False


def test_unknown_aligner_rejected(tmp_path: Path) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "merge-align",
                "--working-dir",
                str(tmp_path / "out"),
                "--aligners",
                "not-a-real-aligner",
            ]
        )


def test_run_merge_align_errors_when_nothing_to_merge(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = build_parser().parse_args(
        ["merge-align", "--working-dir", str(tmp_path / "out")]
    )
    with pytest.raises(SystemExit):
        run_merge_align(args)
    assert "no per-file alignments found" in capsys.readouterr().err


def _build_two_lanes(tmp_path: Path, working_dir: Path) -> None:
    rng = random.Random(21)
    reference_seq = "".join(rng.choice("ACGT") for _ in range(200))
    read_seq = reference_seq[20:70]
    reference = tmp_path / "ref.fasta"
    reference.write_text(f">refA\n{reference_seq}\n")

    lane1 = tmp_path / "lane1.fastq"
    lane2 = tmp_path / "lane2.fastq"
    lane1.write_text(f"@read1\n{read_seq}\n+\n{'I' * len(read_seq)}\n")
    lane2.write_text(f"@read2\n{read_seq}\n+\n{'I' * len(read_seq)}\n")

    build_indexes(
        aligner_names=["bowtie2", "bwa-mem"],
        reference=reference,
        working_dir=working_dir,
        threads=1,
        build_args_overrides={},
    )
    align_units(
        aligner_names=["bowtie2", "bwa-mem"],
        units=[ReadsUnit(lane1), ReadsUnit(lane2)],
        working_dir=working_dir,
        threads=1,
        match_args_overrides={},
        threshold_overrides={"bwa-mem": 0.9},
        read_group=None,
    )


@requires_bowtie2
@requires_bwa
@requires_samtools
def test_run_merge_align_end_to_end_with_default_aligners(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    working_dir = tmp_path / "out"
    _build_two_lanes(tmp_path, working_dir)

    argv = ["merge-align", "--working-dir", str(working_dir)]
    args = build_parser().parse_args(argv)
    monkeypatch.setattr(sys, "argv", ["whichref", *argv])
    run_merge_align(args)

    output = capsys.readouterr().out
    for name in ["bowtie2", "bwa-mem"]:
        output_dir = working_dir / "alignments" / name
        assert f"{name}: " in output
        assert (output_dir / f"{name}.bam").is_file()
        assert (output_dir / f"{name}.bam.bai").is_file()
        assert (output_dir / f"{name}.parquet").is_file()

    report_html = (working_dir / "alignments" / "index.html").read_text()
    assert "bowtie2" in report_html
    assert "bwa-mem" in report_html

    params_path = working_dir / "alignments" / "merge-align-params.toml"
    assert params_path.is_file()
    with params_path.open("rb") as handle:
        document = tomllib.load(handle)
    assert document["command"] == f"whichref {' '.join(argv)}"


@requires_bowtie2
@requires_samtools
def test_run_merge_align_rejects_rerun_without_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    working_dir = tmp_path / "out"
    rng = random.Random(55)
    reference_seq = "".join(rng.choice("ACGT") for _ in range(200))
    read_seq = reference_seq[20:70]
    reference = tmp_path / "ref.fasta"
    reference.write_text(f">refA\n{reference_seq}\n")
    reads1 = tmp_path / "reads.fastq"
    reads1.write_text(f"@read1\n{read_seq}\n+\n{'I' * len(read_seq)}\n")

    build_indexes(
        aligner_names=["bowtie2"],
        reference=reference,
        working_dir=working_dir,
        threads=1,
        build_args_overrides={},
    )
    align_units(
        aligner_names=["bowtie2"],
        units=[ReadsUnit(reads1)],
        working_dir=working_dir,
        threads=1,
        match_args_overrides={},
        threshold_overrides={},
        read_group=None,
    )

    argv = ["merge-align", "--working-dir", str(working_dir), "--aligners", "bowtie2"]
    args = build_parser().parse_args(argv)
    monkeypatch.setattr(sys, "argv", ["whichref", *argv])
    run_merge_align(args)
    capsys.readouterr()

    with pytest.raises(SystemExit):
        run_merge_align(build_parser().parse_args(argv))
    assert "--force" in capsys.readouterr().err

    force_argv = [*argv, "--force"]
    run_merge_align(build_parser().parse_args(force_argv))  # does not raise

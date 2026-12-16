from __future__ import annotations

import shutil
import sys
import tomllib
from pathlib import Path

import pytest

from whichref.cli.index import run_index
from whichref.cli.main import build_parser

requires_bowtie2 = pytest.mark.skipif(
    shutil.which("bowtie2") is None or shutil.which("bowtie2-build") is None,
    reason="bowtie2 not installed",
)
requires_bwa = pytest.mark.skipif(
    shutil.which("bwa") is None, reason="bwa not installed"
)


@pytest.fixture
def reference(tmp_path: Path) -> Path:
    path = tmp_path / "ref.fasta"
    path.write_text(">seq1\nACGTACGTACGTACGTACGT\n")
    return path


def test_requires_reference_and_working_dir() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["index"])


def test_default_aligners(reference: Path, tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["index", "--reference", str(reference), "--working-dir", str(tmp_path / "out")]
    )
    assert args.aligners == ["bowtie2", "bwa-mem"]


def test_unknown_aligner_rejected(reference: Path, tmp_path: Path) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "index",
                "--reference",
                str(reference),
                "--working-dir",
                str(tmp_path / "out"),
                "--aligners",
                "not-a-real-aligner",
            ]
        )


def test_missing_reference_file_rejected(tmp_path: Path) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "index",
                "--reference",
                str(tmp_path / "does-not-exist.fasta"),
                "--working-dir",
                str(tmp_path / "out"),
            ]
        )


def test_bwa_index_args_parsed(reference: Path, tmp_path: Path) -> None:
    args = build_parser().parse_args(
        [
            "index",
            "--reference",
            str(reference),
            "--working-dir",
            str(tmp_path / "out"),
            "--bwa-index-args",
            "-a bwtsw",
        ]
    )
    assert args.bwa_index_args == ["-a", "bwtsw"]


def test_dry_run_prints_commands_without_touching_disk(
    reference: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    working_dir = tmp_path / "out"
    args = build_parser().parse_args(
        [
            "index",
            "--reference",
            str(reference),
            "--working-dir",
            str(working_dir),
            "--aligners",
            "bowtie2",
            "--dry-run",
        ]
    )
    run_index(args)

    output = capsys.readouterr().out
    assert "bowtie2:" in output
    assert "bowtie2-build" in output
    assert not working_dir.exists()


@requires_bowtie2
@requires_bwa
def test_run_index_end_to_end(
    reference: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    working_dir = tmp_path / "out"
    argv = ["index", "--reference", str(reference), "--working-dir", str(working_dir)]
    args = build_parser().parse_args(argv)
    monkeypatch.setattr(sys, "argv", ["whichref", *argv])
    run_index(args)

    output = capsys.readouterr().out
    assert "bowtie2: index built at" in output
    assert "bwa-mem: index built at" in output

    for name in ["bowtie2", "bwa-mem"]:
        assert (working_dir / "index" / name / "build.stdout").is_file()
        assert (working_dir / "index" / name / "build.stderr").is_file()

    params_path = working_dir / "index" / "params.toml"
    assert params_path.is_file()
    with params_path.open("rb") as handle:
        document = tomllib.load(handle)
    assert document["command"] == f"whichref {' '.join(argv)}"
    assert document["parameters"]["reference"] == str(reference)


@requires_bowtie2
def test_run_index_rejects_when_alignments_already_exist(
    reference: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    working_dir = tmp_path / "out"
    alignments_dir = working_dir / "alignments" / "bowtie2"
    alignments_dir.mkdir(parents=True)
    (alignments_dir / "sample.bam").write_bytes(b"")

    args = build_parser().parse_args(
        [
            "index",
            "--reference",
            str(reference),
            "--working-dir",
            str(working_dir),
            "--aligners",
            "bowtie2",
        ]
    )
    with pytest.raises(SystemExit):
        run_index(args)
    assert "already has output" in capsys.readouterr().err


def test_default_force_false(reference: Path, tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["index", "--reference", str(reference), "--working-dir", str(tmp_path / "out")]
    )
    assert args.force is False


@requires_bowtie2
def test_run_index_force_rebuilds_despite_existing_alignments(
    reference: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    working_dir = tmp_path / "out"
    alignments_dir = working_dir / "alignments" / "bowtie2"
    alignments_dir.mkdir(parents=True)
    (alignments_dir / "sample.bam").write_bytes(b"")

    args = build_parser().parse_args(
        [
            "index",
            "--reference",
            str(reference),
            "--working-dir",
            str(working_dir),
            "--aligners",
            "bowtie2",
            "--force",
        ]
    )
    run_index(args)  # does not raise

    output = capsys.readouterr().out
    assert "bowtie2: index built at" in output
    assert (working_dir / "index" / "bowtie2" / "build.stdout").is_file()
    # The pre-existing alignment output is untouched -- --force only skips
    # the safety check, it doesn't clean anything up.
    assert (alignments_dir / "sample.bam").is_file()


def test_run_index_missing_executable_rejected(
    reference: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    args = build_parser().parse_args(
        [
            "index",
            "--reference",
            str(reference),
            "--working-dir",
            str(tmp_path / "out"),
            "--aligners",
            "bowtie2",
        ]
    )
    with pytest.raises(SystemExit):
        run_index(args)
    assert "requires" in capsys.readouterr().err

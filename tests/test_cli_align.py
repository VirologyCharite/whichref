from __future__ import annotations

import random
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

from whichref.cli.align import run_align
from whichref.cli.main import build_parser
from whichref.pipeline import build_indexes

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


@pytest.fixture
def reads1(tmp_path: Path) -> Path:
    path = tmp_path / "reads.fastq"
    path.write_text("@r1\nACGT\n+\n!!!!\n")
    return path


def test_requires_working_dir() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["align"])


def test_run_align_requires_at_least_one_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = build_parser().parse_args(["align", "--working-dir", str(tmp_path / "out")])
    with pytest.raises(SystemExit):
        run_align(args)
    assert "no input files" in capsys.readouterr().err


def test_run_align_reads2_without_reads1_rejected(
    reads1: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = build_parser().parse_args(
        [
            "align",
            "--reads2",
            str(reads1),
            "--working-dir",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(SystemExit):
        run_align(args)
    assert "--reads1 and --reads2" in capsys.readouterr().err


def test_run_align_reads1_reads2_count_mismatch_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    r1a = tmp_path / "a_R1.fastq"
    r1b = tmp_path / "b_R1.fastq"
    r2a = tmp_path / "a_R2.fastq"
    for path in (r1a, r1b, r2a):
        path.write_text("@r\nACGT\n+\n!!!!\n")
    args = build_parser().parse_args(
        [
            "align",
            "--reads1",
            f"{r1a},{r1b}",
            "--reads2",
            str(r2a),
            "--working-dir",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(SystemExit):
        run_align(args)
    assert "must list the same number of files" in capsys.readouterr().err


def test_reads1_comma_separated_and_repeated_accumulate(tmp_path: Path) -> None:
    paths = [tmp_path / f"r{i}.fastq" for i in range(3)]
    for path in paths:
        path.write_text("@r\nACGT\n+\n!!!!\n")
    args = build_parser().parse_args(
        [
            "align",
            "--reads1",
            f"{paths[0]},{paths[1]}",
            "--reads1",
            str(paths[2]),
            "--working-dir",
            str(tmp_path / "out"),
        ]
    )
    assert args.reads1 == paths


def test_reads_missing_file_rejected(tmp_path: Path) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "align",
                "--reads",
                str(tmp_path / "does-not-exist.fastq"),
                "--working-dir",
                str(tmp_path / "out"),
            ]
        )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("ID:lane1", [("ID", "lane1")]),
        (
            "ID:lane1,SM:sample1,LB:lib1,PL:ILLUMINA",
            [("ID", "lane1"), ("SM", "sample1"), ("LB", "lib1"), ("PL", "ILLUMINA")],
        ),
    ],
)
def test_read_group_parsed(
    reads1: Path, tmp_path: Path, value: str, expected: list[tuple[str, str]]
) -> None:
    args = build_parser().parse_args(
        [
            "align",
            "--reads",
            str(reads1),
            "--working-dir",
            str(tmp_path / "out"),
            "--read-group",
            value,
        ]
    )
    assert args.read_group == expected


def test_read_group_without_id_rejected(reads1: Path, tmp_path: Path) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "align",
                "--reads",
                str(reads1),
                "--working-dir",
                str(tmp_path / "out"),
                "--read-group",
                "SM:sample1",
            ]
        )


@pytest.mark.parametrize(
    ("aligners_arg", "expected"),
    [
        (None, ["bowtie2", "bwa-mem"]),
        ("bowtie2,bwa-mem2", ["bowtie2", "bwa-mem2"]),
        ("bwa-aln", ["bwa-aln"]),
    ],
)
def test_aligners_parsing(
    reads1: Path,
    tmp_path: Path,
    aligners_arg: str | None,
    expected: list[str],
) -> None:
    argv = [
        "align",
        "--reads",
        str(reads1),
        "--working-dir",
        str(tmp_path / "out"),
    ]
    if aligners_arg is not None:
        argv += ["--aligners", aligners_arg]
    args = build_parser().parse_args(argv)
    assert args.aligners == expected


def test_unknown_aligner_rejected(reads1: Path, tmp_path: Path) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "align",
                "--reads",
                str(reads1),
                "--working-dir",
                str(tmp_path / "out"),
                "--aligners",
                "not-a-real-aligner",
            ]
        )


def test_bowtie2_match_args_parsed_as_list(reads1: Path, tmp_path: Path) -> None:
    args = build_parser().parse_args(
        [
            "align",
            "--reads",
            str(reads1),
            "--working-dir",
            str(tmp_path / "out"),
            "--bowtie2-match-args",
            "--local -p 4",
        ]
    )
    assert args.bowtie2_match_args == ["--local", "-p", "4"]


def test_default_threads_threshold_and_force(reads1: Path, tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["align", "--reads", str(reads1), "--working-dir", str(tmp_path / "out")]
    )
    assert args.threads == 1
    assert args.bwa_mem_threshold == 0.9
    assert args.force is False


def test_force_flag_parsed(reads1: Path, tmp_path: Path) -> None:
    args = build_parser().parse_args(
        [
            "align",
            "--reads",
            str(reads1),
            "--working-dir",
            str(tmp_path / "out"),
            "--force",
        ]
    )
    assert args.force is True


@pytest.mark.parametrize("value", ["0.1", "1.5", "not-a-number"])
def test_invalid_threshold_rejected(reads1: Path, tmp_path: Path, value: str) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "align",
                "--reads",
                str(reads1),
                "--working-dir",
                str(tmp_path / "out"),
                "--bwa-mem-threshold",
                value,
            ]
        )


def test_dry_run_prints_commands_per_unit_without_index(
    reads1: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    working_dir = tmp_path / "out"
    args = build_parser().parse_args(
        [
            "align",
            "--reads",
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
    assert "-U" in output
    assert str(reads1) in output
    assert not working_dir.exists()


def test_dry_run_shows_bwa_mem_piped_through_unmapped_filter(
    reads1: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = build_parser().parse_args(
        [
            "align",
            "--reads",
            str(reads1),
            "--working-dir",
            str(tmp_path / "out"),
            "--aligners",
            "bwa-mem",
            "--dry-run",
        ]
    )
    run_align(args)

    output = capsys.readouterr().out
    assert "bwa mem" in output
    assert "| samtools view -h -F 4 >" in output


def test_run_align_requires_index_first(
    reads1: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    working_dir = tmp_path / "out"
    args = build_parser().parse_args(
        [
            "align",
            "--reads",
            str(reads1),
            "--working-dir",
            str(working_dir),
            "--aligners",
            "bowtie2",
        ]
    )
    with pytest.raises(SystemExit):
        run_align(args)
    assert "whichref index" in capsys.readouterr().err


def _reference_and_read(tmp_path: Path, seed: int) -> tuple[Path, str]:
    rng = random.Random(seed)
    reference_seq = "".join(rng.choice("ACGT") for _ in range(200))
    read_seq = reference_seq[20:70]
    reference = tmp_path / "ref.fasta"
    reference.write_text(f">refA\n{reference_seq}\n")
    return reference, read_seq


@requires_bowtie2
@requires_bwa
@requires_samtools
def test_run_align_end_to_end_writes_per_file_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference, read_seq = _reference_and_read(tmp_path, 7)
    reads1 = tmp_path / "reads.fastq"
    reads1.write_text(f"@read1\n{read_seq}\n+\n{'I' * len(read_seq)}\n")

    working_dir = tmp_path / "out"
    build_indexes(
        aligner_names=["bowtie2", "bwa-mem"],
        reference=reference,
        working_dir=working_dir,
        threads=1,
        build_args_overrides={},
    )

    argv = [
        "align",
        "--reads",
        str(reads1),
        "--working-dir",
        str(working_dir),
        "--read-group",
        "ID:lane1,SM:sample1",
    ]
    args = build_parser().parse_args(argv)
    monkeypatch.setattr(sys, "argv", ["whichref", *argv])
    run_align(args)

    output = capsys.readouterr().out
    assert "bowtie2: reads:" in output
    assert "bwa-mem: reads:" in output

    for name in ["bowtie2", "bwa-mem"]:
        output_dir = working_dir / "alignments" / name
        assert (output_dir / "reads.bam").is_file()
        assert (output_dir / "reads.parquet").is_file()
        assert (output_dir / "reads.stderr").is_file()

    params_files = list((working_dir / "alignments" / "params").glob("align-*.toml"))
    assert len(params_files) == 1
    with params_files[0].open("rb") as handle:
        document = tomllib.load(handle)
    assert document["command"] == f"whichref {' '.join(argv)}"
    assert document["parameters"]["reads"] == [str(reads1)]
    assert document["parameters"]["read_group"] == [["ID", "lane1"], ["SM", "sample1"]]

    timing = document["timing"]
    assert timing["started_at"] <= timing["finished_at"]


@requires_bowtie2
@requires_bwa
@requires_samtools
def test_run_align_rejects_rerun_without_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reference, read_seq = _reference_and_read(tmp_path, 9)
    reads1 = tmp_path / "reads.fastq"
    reads1.write_text(f"@read1\n{read_seq}\n+\n{'I' * len(read_seq)}\n")

    working_dir = tmp_path / "out"
    build_indexes(
        aligner_names=["bowtie2"],
        reference=reference,
        working_dir=working_dir,
        threads=1,
        build_args_overrides={},
    )

    argv = [
        "align",
        "--reads",
        str(reads1),
        "--working-dir",
        str(working_dir),
        "--aligners",
        "bowtie2",
    ]
    args = build_parser().parse_args(argv)
    monkeypatch.setattr(sys, "argv", ["whichref", *argv])
    run_align(args)
    capsys.readouterr()

    with pytest.raises(SystemExit):
        run_align(build_parser().parse_args(argv))
    assert "--force" in capsys.readouterr().err

    force_argv = [*argv, "--force"]
    run_align(build_parser().parse_args(force_argv))  # does not raise


def test_run_align_rejects_duplicate_basenames_in_one_invocation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    reads_a = dir_a / "sample.fastq"
    reads_b = dir_b / "sample.fastq"
    reads_a.write_text("@r\nACGT\n+\n!!!!\n")
    reads_b.write_text("@r\nACGT\n+\n!!!!\n")

    working_dir = tmp_path / "out"
    index_dir = working_dir / "index" / "bowtie2"
    index_dir.mkdir(parents=True)
    (index_dir / "index.1.bt2").write_bytes(b"")

    args = build_parser().parse_args(
        [
            "align",
            "--reads",
            f"{reads_a},{reads_b}",
            "--working-dir",
            str(working_dir),
            "--aligners",
            "bowtie2",
        ]
    )
    with pytest.raises(SystemExit):
        run_align(args)
    assert "is used by both" in capsys.readouterr().err

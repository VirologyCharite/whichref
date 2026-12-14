from __future__ import annotations

import random
import shutil
from pathlib import Path

import polars as pl
import pytest

from whichref.pipeline import (
    WorkingDirectoryNotEmptyError,
    check_aligners_available,
    plan_pipeline,
    prepare_working_dir,
    run_pipeline,
)

requires_bowtie2 = pytest.mark.skipif(
    shutil.which("bowtie2") is None or shutil.which("bowtie2-build") is None,
    reason="bowtie2 not installed",
)
requires_bwa = pytest.mark.skipif(
    shutil.which("bwa") is None, reason="bwa not installed"
)


def test_prepare_working_dir_creates_missing(tmp_path: Path) -> None:
    working_dir = tmp_path / "out"
    prepare_working_dir(working_dir)
    assert working_dir.is_dir()


def test_prepare_working_dir_accepts_empty_existing(tmp_path: Path) -> None:
    working_dir = tmp_path / "out"
    working_dir.mkdir()
    prepare_working_dir(working_dir)
    assert working_dir.is_dir()


def test_prepare_working_dir_rejects_nonempty(tmp_path: Path) -> None:
    working_dir = tmp_path / "out"
    working_dir.mkdir()
    (working_dir / "stale.txt").write_text("leftover")
    with pytest.raises(WorkingDirectoryNotEmptyError):
        prepare_working_dir(working_dir)


def test_check_aligners_available_reports_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    missing = check_aligners_available(["bowtie2"])
    assert missing == {"bowtie2": ["bowtie2", "bowtie2-build"]}


def test_check_aligners_available_empty_when_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    missing = check_aligners_available(["bowtie2"])
    assert missing == {}


def test_plan_pipeline_does_not_touch_disk(tmp_path: Path) -> None:
    reference = tmp_path / "ref.fasta"
    reads1 = tmp_path / "reads1.fastq"
    reads2 = tmp_path / "reads2.fastq"
    working_dir = tmp_path / "out"

    plan = plan_pipeline(
        aligner_names=["bowtie2", "bwa-mem"],
        reference=reference,
        reads1=reads1,
        reads2=reads2,
        working_dir=working_dir,
        threads=4,
        build_args_overrides={},
        match_args_overrides={},
        threshold_overrides={"bwa-mem": 0.5},
    )

    assert not working_dir.exists()
    assert plan["bowtie2"]["build_command"] == [
        "bowtie2-build",
        "--threads",
        "4",
        str(reference),
        str(working_dir / "index" / "bowtie2" / "index"),
    ]
    assert plan["bowtie2"]["align_command"] == [
        "bowtie2",
        "--threads",
        "4",
        "--local",
        "--no-unal",
        "--all",
        "-x",
        str(working_dir / "index" / "bowtie2" / "index"),
        "-1",
        str(reads1),
        "-2",
        str(reads2),
    ]
    assert plan["bwa-mem"]["build_command"] == [
        "bwa",
        "index",
        "-p",
        str(working_dir / "index" / "bwa-mem" / "index"),
        str(reference),
    ]
    assert plan["bwa-mem"]["align_command"] == [
        "bwa",
        "mem",
        "-t",
        "4",
        "-h",
        "1000",
        "-u",
        "-z",
        "0.5",
        str(working_dir / "index" / "bwa-mem" / "index"),
        str(reads1),
        str(reads2),
    ]


@requires_bowtie2
@requires_bwa
def test_run_pipeline_end_to_end(tmp_path: Path) -> None:
    rng = random.Random(42)
    reference_seq = "".join(rng.choice("ACGT") for _ in range(200))
    read_seq = reference_seq[20:70]

    reference = tmp_path / "ref.fasta"
    reference.write_text(f">refA\n{reference_seq}\n")
    reads1 = tmp_path / "reads.fastq"
    reads1.write_text(f"@read1\n{read_seq}\n+\n{'I' * len(read_seq)}\n")

    working_dir = tmp_path / "out"
    prepare_working_dir(working_dir)

    result = run_pipeline(
        aligner_names=["bowtie2", "bwa-mem"],
        reference=reference,
        reads1=reads1,
        reads2=None,
        working_dir=working_dir,
        threads=1,
        build_args_overrides={},
        match_args_overrides={},
        threshold_overrides={"bwa-mem": 0.9},
    )

    assert set(result) == {"bowtie2", "bwa-mem"}
    for name in ["bowtie2", "bwa-mem"]:
        alignments_dir = working_dir / "alignments"
        summary = result[name]
        assert summary["rows"] >= 1
        assert summary["reads"] == 1
        assert summary["references_matched"] == 1
        assert summary["references_total"] == 1
        assert summary["sam_path"] == alignments_dir / f"{name}.sam"
        assert summary["parquet_path"] == alignments_dir / f"{name}.parquet"

        frame = pl.read_parquet(summary["parquet_path"])
        assert frame.height >= 1
        assert set(frame["reference"].to_list()) == {"refA"}
        assert summary["sam_path"].is_file()
        assert (alignments_dir / f"{name}.stderr").is_file()
        assert (working_dir / "index" / name / "build.stdout").is_file()
        assert (working_dir / "index" / name / "build.stderr").is_file()

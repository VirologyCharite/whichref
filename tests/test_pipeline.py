from __future__ import annotations

import random
import shutil
from pathlib import Path

import polars as pl
import pytest

from whichref.pipeline import (
    OutputDirectoryNotEmptyError,
    check_aligners_available,
    prepare_output_dir,
    run_pipeline,
)

requires_bowtie2 = pytest.mark.skipif(
    shutil.which("bowtie2") is None or shutil.which("bowtie2-build") is None,
    reason="bowtie2 not installed",
)
requires_bwa = pytest.mark.skipif(
    shutil.which("bwa") is None, reason="bwa not installed"
)


def test_prepare_output_dir_creates_missing(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    prepare_output_dir(output_dir)
    assert output_dir.is_dir()


def test_prepare_output_dir_accepts_empty_existing(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    prepare_output_dir(output_dir)
    assert output_dir.is_dir()


def test_prepare_output_dir_rejects_nonempty(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "stale.txt").write_text("leftover")
    with pytest.raises(OutputDirectoryNotEmptyError):
        prepare_output_dir(output_dir)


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

    output_dir = tmp_path / "out"
    prepare_output_dir(output_dir)

    run_pipeline(
        aligner_names=["bowtie2", "bwa-mem"],
        reference=reference,
        reads1=reads1,
        reads2=None,
        output_dir=output_dir,
        threads=1,
        threshold=0.9,
        build_args_overrides={},
        match_args_overrides={},
        threshold_overrides={},
    )

    for name in ["bowtie2", "bwa-mem"]:
        alignments_dir = output_dir / "alignments"
        parquet_path = alignments_dir / f"{name}.parquet"
        frame = pl.read_parquet(parquet_path)
        assert frame.height >= 1
        assert set(frame["reference"].to_list()) == {"refA"}
        assert (alignments_dir / f"{name}.stdout").is_file()
        assert (alignments_dir / f"{name}.stderr").is_file()
        assert (output_dir / "index" / name / "build.stdout").is_file()
        assert (output_dir / "index" / name / "build.stderr").is_file()

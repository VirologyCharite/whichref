from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path

import polars as pl
import pytest

from whichref.pipeline import (
    DownstreamOutputsExistError,
    IndexNotBuiltError,
    InputCollisionError,
    OutputExistsError,
    ReadsUnit,
    align_units,
    aligners_with_unit_outputs,
    build_indexes,
    check_aligners_available,
    check_basenames,
    check_index_built,
    check_safe_to_align,
    check_safe_to_cluster,
    check_safe_to_index,
    check_samtools_available,
    merge_align,
    plan_align,
    plan_indexes,
    unit_basename,
    validate_align_request,
)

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


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("sample.fastq", "sample"),
        ("sample.fq", "sample"),
        ("sample.fastq.gz", "sample"),
        ("sample.fq.gz", "sample"),
        ("sample.weird.ext", "sample.weird.ext"),
    ],
)
def test_unit_basename_strips_known_extensions(
    tmp_path: Path, filename: str, expected: str
) -> None:
    unit = ReadsUnit(tmp_path / filename)
    assert unit_basename(unit) == expected


def test_unit_basename_paired_uses_reads1(tmp_path: Path) -> None:
    unit = ReadsUnit(tmp_path / "sample_R1.fastq.gz", tmp_path / "sample_R2.fastq.gz")
    assert unit_basename(unit) == "sample_R1"


def test_check_basenames_accepts_unique(tmp_path: Path) -> None:
    units = [ReadsUnit(tmp_path / "a.fastq"), ReadsUnit(tmp_path / "b.fastq")]
    check_basenames(units)  # does not raise


def test_check_basenames_rejects_duplicate(tmp_path: Path) -> None:
    units = [
        ReadsUnit(tmp_path / "a" / "sample.fastq"),
        ReadsUnit(tmp_path / "b" / "sample.fastq"),
    ]
    with pytest.raises(InputCollisionError):
        check_basenames(units)


def test_check_basenames_rejects_reserved_aligner_name(tmp_path: Path) -> None:
    units = [ReadsUnit(tmp_path / "bowtie2.fastq")]
    with pytest.raises(InputCollisionError):
        check_basenames(units)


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


def test_check_samtools_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert check_samtools_available() is False
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    assert check_samtools_available() is True


def test_check_safe_to_index_ok_when_empty(tmp_path: Path) -> None:
    check_safe_to_index(tmp_path / "out")  # does not raise


def test_check_safe_to_index_raises_when_alignments_exist(tmp_path: Path) -> None:
    working_dir = tmp_path / "out"
    alignments_dir = working_dir / "alignments" / "bowtie2"
    alignments_dir.mkdir(parents=True)
    (alignments_dir / "sample.bam").write_bytes(b"")
    with pytest.raises(DownstreamOutputsExistError):
        check_safe_to_index(working_dir)


def test_check_safe_to_index_raises_when_clusters_exist(tmp_path: Path) -> None:
    working_dir = tmp_path / "out"
    clusters_dir = working_dir / "clusters"
    clusters_dir.mkdir(parents=True)
    (clusters_dir / "bowtie2.parquet").write_bytes(b"")
    with pytest.raises(DownstreamOutputsExistError):
        check_safe_to_index(working_dir)


def test_check_safe_to_index_force_skips_the_check(tmp_path: Path) -> None:
    working_dir = tmp_path / "out"
    clusters_dir = working_dir / "clusters"
    clusters_dir.mkdir(parents=True)
    (clusters_dir / "bowtie2.parquet").write_bytes(b"")
    check_safe_to_index(working_dir, force=True)  # does not raise


def test_check_safe_to_cluster_ok_when_empty(tmp_path: Path) -> None:
    check_safe_to_cluster(tmp_path / "clusters")  # does not raise


def test_check_safe_to_cluster_raises_when_output_exists(tmp_path: Path) -> None:
    clusters_dir = tmp_path / "clusters"
    clusters_dir.mkdir(parents=True)
    (clusters_dir / "bowtie2.parquet").write_bytes(b"")
    with pytest.raises(OutputExistsError):
        check_safe_to_cluster(clusters_dir)


def test_check_safe_to_cluster_force_skips_the_check(tmp_path: Path) -> None:
    clusters_dir = tmp_path / "clusters"
    clusters_dir.mkdir(parents=True)
    (clusters_dir / "bowtie2.parquet").write_bytes(b"")
    check_safe_to_cluster(clusters_dir, force=True)  # does not raise


def test_plan_indexes_does_not_touch_disk(tmp_path: Path) -> None:
    reference = tmp_path / "ref.fasta"
    working_dir = tmp_path / "out"

    plan = plan_indexes(
        aligner_names=["bowtie2", "bwa-mem"],
        reference=reference,
        working_dir=working_dir,
        threads=4,
        build_args_overrides={},
    )

    assert not working_dir.exists()
    assert plan["bowtie2"]["build_command"] == [
        "bowtie2-build",
        "--threads",
        "4",
        str(reference),
        str(working_dir / "index" / "bowtie2" / "index"),
    ]
    assert plan["bowtie2"]["stdout_path"] == (
        working_dir / "index" / "bowtie2" / "build.stdout"
    )
    assert plan["bowtie2"]["stderr_path"] == (
        working_dir / "index" / "bowtie2" / "build.stderr"
    )
    assert plan["bwa-mem"]["build_command"] == [
        "bwa",
        "index",
        "-p",
        str(working_dir / "index" / "bwa-mem" / "index"),
        str(reference),
    ]


def test_plan_align_does_not_touch_disk(tmp_path: Path) -> None:
    working_dir = tmp_path / "out"
    units = [ReadsUnit(tmp_path / "reads1.fastq", tmp_path / "reads2.fastq")]

    plan = plan_align(
        aligner_names=["bowtie2"],
        units=units,
        working_dir=working_dir,
        threads=4,
        match_args_overrides={},
        threshold_overrides={},
        read_group=None,
    )

    assert not working_dir.exists()
    [unit_plan] = plan["bowtie2"]
    assert unit_plan["align_command"] == [
        "bowtie2",
        "--threads",
        "4",
        "--local",
        "--no-unal",
        "--all",
        "-x",
        str(working_dir / "index" / "bowtie2" / "index"),
        "-1",
        str(tmp_path / "reads1.fastq"),
        "-2",
        str(tmp_path / "reads2.fastq"),
    ]
    output_dir = working_dir / "alignments" / "bowtie2"
    assert unit_plan["sam_path"] == output_dir / ".reads1.sam.tmp"
    assert unit_plan["stderr_path"] == output_dir / "reads1.stderr"
    assert unit_plan["bam_path"] == output_dir / "reads1.bam"
    assert unit_plan["sort_command"] == [
        "samtools",
        "sort",
        "-@",
        "3",
        "-O",
        "bam",
        "-o",
        str(output_dir / "reads1.bam"),
        str(output_dir / ".reads1.sam.tmp"),
    ]


def test_check_index_built_reports_missing(tmp_path: Path) -> None:
    working_dir = tmp_path / "out"
    assert check_index_built(["bowtie2"], working_dir) == ["bowtie2"]


def _reference_and_read(tmp_path: Path, seed: int) -> tuple[Path, str]:
    rng = random.Random(seed)
    reference_seq = "".join(rng.choice("ACGT") for _ in range(200))
    read_seq = reference_seq[20:70]
    reference = tmp_path / "ref.fasta"
    reference.write_text(f">refA\n{reference_seq}\n")
    return reference, read_seq


def _write_fastq(path: Path, read_name: str, seq: str) -> None:
    path.write_text(f"@{read_name}\n{seq}\n+\n{'I' * len(seq)}\n")


@requires_bowtie2
@requires_bwa
def test_build_indexes_end_to_end(tmp_path: Path) -> None:
    reference, _ = _reference_and_read(tmp_path, 1)
    working_dir = tmp_path / "out"

    result = build_indexes(
        aligner_names=["bowtie2", "bwa-mem"],
        reference=reference,
        working_dir=working_dir,
        threads=1,
        build_args_overrides={},
    )

    for name in ["bowtie2", "bwa-mem"]:
        assert check_index_built([name], working_dir) == []
        assert (working_dir / "index" / name / "build.stdout").is_file()
        assert (working_dir / "index" / name / "build.stderr").is_file()
    assert result["bowtie2"] == working_dir / "index" / "bowtie2" / "index"


@requires_bowtie2
@requires_bwa
@requires_samtools
def test_align_units_end_to_end(tmp_path: Path) -> None:
    reference, read_seq = _reference_and_read(tmp_path, 42)
    working_dir = tmp_path / "out"
    build_indexes(
        aligner_names=["bowtie2", "bwa-mem"],
        reference=reference,
        working_dir=working_dir,
        threads=1,
        build_args_overrides={},
    )

    reads1 = tmp_path / "reads.fastq"
    _write_fastq(reads1, "read1", read_seq)
    units = [ReadsUnit(reads1)]

    result = align_units(
        aligner_names=["bowtie2", "bwa-mem"],
        units=units,
        working_dir=working_dir,
        threads=1,
        match_args_overrides={},
        threshold_overrides={"bwa-mem": 0.9},
        read_group=None,
    )

    assert set(result) == {"bowtie2", "bwa-mem"}
    for name in ["bowtie2", "bwa-mem"]:
        [summary] = result[name]
        output_dir = working_dir / "alignments" / name
        assert summary["basename"] == "reads"
        assert summary["rows"] >= 1
        assert summary["reads"] == 1
        assert summary["references_matched"] == 1
        assert summary["references_total"] == 1
        assert summary["bam_path"] == output_dir / "reads.bam"
        assert summary["parquet_path"] == output_dir / "reads.parquet"
        assert summary["bam_path"].is_file()
        assert not (output_dir / ".reads.sam.tmp").exists()

        frame = pl.read_parquet(summary["parquet_path"])
        assert frame.height >= 1
        assert set(frame["reference"].to_list()) == {"refA"}


@requires_bowtie2
@requires_bwa
@requires_samtools
def test_align_units_drops_unmapped_reads_from_bam(tmp_path: Path) -> None:
    reference, read_seq = _reference_and_read(tmp_path, 3)
    working_dir = tmp_path / "out"
    build_indexes(
        aligner_names=["bowtie2", "bwa-mem"],
        reference=reference,
        working_dir=working_dir,
        threads=1,
        build_args_overrides={},
    )

    reads1 = tmp_path / "reads.fastq"
    unmapped_seq = "".join(random.Random(99).choice("ACGT") for _ in range(50))
    reads1.write_text(
        f"@keptread\n{read_seq}\n+\n{'I' * len(read_seq)}\n"
        f"@droppedread\n{unmapped_seq}\n+\n{'I' * len(unmapped_seq)}\n"
    )
    units = [ReadsUnit(reads1)]

    result = align_units(
        aligner_names=["bowtie2", "bwa-mem"],
        units=units,
        working_dir=working_dir,
        threads=1,
        match_args_overrides={},
        threshold_overrides={"bwa-mem": 0.9},
        read_group=None,
    )

    for name in ["bowtie2", "bwa-mem"]:
        bam_path = result[name][0]["bam_path"]
        names_in_bam = subprocess.run(
            ["samtools", "view", str(bam_path)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert "keptread" in names_in_bam
        assert "droppedread" not in names_in_bam


@requires_bowtie2
@requires_bwa
@requires_samtools
def test_align_units_applies_read_group(tmp_path: Path) -> None:
    reference, read_seq = _reference_and_read(tmp_path, 7)
    working_dir = tmp_path / "out"
    build_indexes(
        aligner_names=["bowtie2", "bwa-mem"],
        reference=reference,
        working_dir=working_dir,
        threads=1,
        build_args_overrides={},
    )

    reads1 = tmp_path / "reads.fastq"
    _write_fastq(reads1, "read1", read_seq)
    units = [ReadsUnit(reads1)]
    read_group = [("ID", "lane1"), ("SM", "sample1")]

    result = align_units(
        aligner_names=["bowtie2", "bwa-mem"],
        units=units,
        working_dir=working_dir,
        threads=1,
        match_args_overrides={},
        threshold_overrides={"bwa-mem": 0.9},
        read_group=read_group,
    )

    for name in ["bowtie2", "bwa-mem"]:
        bam_path = result[name][0]["bam_path"]
        header = subprocess.run(
            ["samtools", "view", "-H", str(bam_path)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert "ID:lane1" in header
        assert "SM:sample1" in header
        record = subprocess.run(
            ["samtools", "view", str(bam_path)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert "RG:Z:lane1" in record


def test_check_safe_to_align_detects_merged_output(tmp_path: Path) -> None:
    working_dir = tmp_path / "out"
    output_dir = working_dir / "alignments" / "bowtie2"
    output_dir.mkdir(parents=True)
    (output_dir / "bowtie2.bam").write_bytes(b"")
    assert check_safe_to_align(["bowtie2"], working_dir) == ["bowtie2"]


def test_validate_align_request_raises_index_not_built(tmp_path: Path) -> None:
    working_dir = tmp_path / "out"
    units = [ReadsUnit(tmp_path / "reads.fastq")]
    with pytest.raises(IndexNotBuiltError):
        validate_align_request(["bowtie2"], units, working_dir, force=False)


def test_validate_align_request_raises_output_exists_without_force(
    tmp_path: Path,
) -> None:
    working_dir = tmp_path / "out"
    index_dir = working_dir / "index" / "bowtie2"
    index_dir.mkdir(parents=True)
    (index_dir / "index.1.bt2").write_bytes(b"")

    reads1 = tmp_path / "reads.fastq"
    reads1.write_text("@r\nACGT\n+\nIIII\n")
    output_dir = working_dir / "alignments" / "bowtie2"
    output_dir.mkdir(parents=True)
    (output_dir / "reads.bam").write_bytes(b"")

    units = [ReadsUnit(reads1)]
    with pytest.raises(OutputExistsError):
        validate_align_request(["bowtie2"], units, working_dir, force=False)
    validate_align_request(["bowtie2"], units, working_dir, force=True)


@requires_bowtie2
@requires_bwa
@requires_samtools
def test_merge_align_end_to_end(tmp_path: Path) -> None:
    reference, read_seq = _reference_and_read(tmp_path, 13)
    working_dir = tmp_path / "out"
    build_indexes(
        aligner_names=["bowtie2", "bwa-mem"],
        reference=reference,
        working_dir=working_dir,
        threads=1,
        build_args_overrides={},
    )

    reads_a = tmp_path / "lane1.fastq"
    reads_b = tmp_path / "lane2.fastq"
    _write_fastq(reads_a, "read1", read_seq)
    _write_fastq(reads_b, "read2", read_seq)
    units = [ReadsUnit(reads_a), ReadsUnit(reads_b)]

    align_units(
        aligner_names=["bowtie2", "bwa-mem"],
        units=units,
        working_dir=working_dir,
        threads=1,
        match_args_overrides={},
        threshold_overrides={"bwa-mem": 0.9},
        read_group=None,
    )

    assert aligners_with_unit_outputs(working_dir) == ["bowtie2", "bwa-mem"]

    result = merge_align(
        aligner_names=["bowtie2", "bwa-mem"],
        working_dir=working_dir,
        threads=1,
        force=False,
    )

    for name in ["bowtie2", "bwa-mem"]:
        output_dir = working_dir / "alignments" / name
        summary = result[name]
        assert summary["reads"] == 2
        assert summary["bam_path"] == output_dir / f"{name}.bam"
        assert summary["parquet_path"] == output_dir / f"{name}.parquet"
        assert summary["bam_path"].is_file()
        assert (
            summary["bam_path"].with_suffix(".bam.bai").exists()
            or (output_dir / f"{name}.bam.bai").is_file()
        )

        frame = pl.read_parquet(summary["parquet_path"])
        assert frame.height == summary["rows"]


def test_merge_align_raises_without_unit_outputs(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        merge_align(["bowtie2"], tmp_path / "out", threads=1, force=False)


@requires_samtools
def test_merge_align_raises_without_force_when_merged_exists(tmp_path: Path) -> None:
    working_dir = tmp_path / "out"
    output_dir = working_dir / "alignments" / "bowtie2"
    output_dir.mkdir(parents=True)
    (output_dir / "unit.bam").write_bytes(b"")
    (output_dir / "bowtie2.bam").write_bytes(b"")

    with pytest.raises(OutputExistsError):
        merge_align(["bowtie2"], working_dir, threads=1, force=False)

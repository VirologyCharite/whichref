from __future__ import annotations

import random
import shutil
import sys
import tomllib
from pathlib import Path

import polars as pl
import pytest

from whichref.cli.cluster import run_cluster
from whichref.cli.main import build_parser
from whichref.pipeline import ReadsUnit, align_units, build_indexes, merge_align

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


def _build_merged_alignments(
    aligner_names: list[str],
    reference: Path,
    reads1: Path,
    reads2: Path | None,
    working_dir: Path,
    threads: int,
    threshold_overrides: dict[str, float],
) -> None:
    build_indexes(
        aligner_names=aligner_names,
        reference=reference,
        working_dir=working_dir,
        threads=threads,
        build_args_overrides={},
    )
    align_units(
        aligner_names=aligner_names,
        units=[ReadsUnit(reads1, reads2)],
        working_dir=working_dir,
        threads=threads,
        match_args_overrides={},
        threshold_overrides=threshold_overrides,
        read_group=None,
    )
    merge_align(
        aligner_names=aligner_names,
        working_dir=working_dir,
        threads=threads,
        force=False,
    )


def test_requires_working_dir() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["cluster"])


def test_defaults(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["cluster", "--working-dir", str(tmp_path / "out")]
    )
    assert args.cluster_method == "size-filtering"
    assert args.jaccard_merge_if_gte_threshold == 0.8
    assert args.cluster_subtract is True
    assert args.quiet is False
    assert args.reference_metadata is None


def test_reference_metadata_requires_existing_file(tmp_path: Path) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "cluster",
                "--working-dir",
                str(tmp_path / "out"),
                "--reference-metadata",
                str(tmp_path / "does-not-exist.tsv"),
            ]
        )


def test_reference_metadata_parsed(tmp_path: Path) -> None:
    metadata_path = tmp_path / "metadata.tsv"
    metadata_path.write_text("id\tspecies\nrefA\tE. coli\n")
    args = build_parser().parse_args(
        [
            "cluster",
            "--working-dir",
            str(tmp_path / "out"),
            "--reference-metadata",
            str(metadata_path),
        ]
    )
    assert args.reference_metadata == metadata_path


def test_quiet_flag(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["cluster", "--working-dir", str(tmp_path / "out"), "--quiet"]
    )
    assert args.quiet is True


def test_no_cluster_subtract_disables_it(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["cluster", "--working-dir", str(tmp_path / "out"), "--no-cluster-subtract"]
    )
    assert args.cluster_subtract is False


def test_force_flag_default_false(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["cluster", "--working-dir", str(tmp_path / "out")]
    )
    assert args.force is False


def test_force_flag_parsed(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["cluster", "--working-dir", str(tmp_path / "out"), "--force"]
    )
    assert args.force is True


def test_title_defaults_to_none(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["cluster", "--working-dir", str(tmp_path / "out")]
    )
    assert args.title is None


def test_title_parsed(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["cluster", "--working-dir", str(tmp_path / "out"), "--title", "Patient 42"]
    )
    assert args.title == "Patient 42"


def test_unknown_cluster_method_rejected(tmp_path: Path) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "cluster",
                "--working-dir",
                str(tmp_path / "out"),
                "--cluster-method",
                "not-a-real-method",
            ]
        )


@pytest.mark.parametrize("value", ["-0.1", "1.1", "not-a-number"])
def test_invalid_fraction_rejected(tmp_path: Path, value: str) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "cluster",
                "--working-dir",
                str(tmp_path / "out"),
                "--jaccard-merge-if-gte-threshold",
                value,
            ]
        )


def test_custom_merge_threshold_parsed(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        [
            "cluster",
            "--working-dir",
            str(tmp_path / "out"),
            "--jaccard-merge-if-gte-threshold",
            "0.9",
        ]
    )
    assert args.jaccard_merge_if_gte_threshold == 0.9


def test_run_cluster_requires_existing_alignments(tmp_path: Path) -> None:
    working_dir = tmp_path / "out"
    working_dir.mkdir()
    args = build_parser().parse_args(["cluster", "--working-dir", str(working_dir)])
    with pytest.raises(SystemExit):
        run_cluster(args)


@requires_bowtie2
@requires_bwa
@requires_samtools
def test_run_cluster_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = random.Random(99)
    reference_seq = "".join(rng.choice("ACGT") for _ in range(200))
    read_seq = reference_seq[20:70]

    reference = tmp_path / "ref.fasta"
    reference.write_text(f">refA\n{reference_seq}\n")
    reads1 = tmp_path / "reads.fastq"
    reads1.write_text(f"@read1\n{read_seq}\n+\n{'I' * len(read_seq)}\n")

    working_dir = tmp_path / "out"
    _build_merged_alignments(
        aligner_names=["bowtie2", "bwa-mem"],
        reference=reference,
        reads1=reads1,
        reads2=None,
        working_dir=working_dir,
        threads=1,
        threshold_overrides={"bwa-mem": 0.9},
    )
    capsys.readouterr()

    argv = ["cluster", "--working-dir", str(working_dir)]
    args = build_parser().parse_args(argv)
    monkeypatch.setattr(sys, "argv", ["whichref", *argv])
    run_cluster(args)

    output = capsys.readouterr().out
    for name in ["bowtie2", "bwa-mem"]:
        clusters_path = working_dir / "clusters" / f"{name}.parquet"
        frame = pl.read_parquet(clusters_path)
        assert frame.to_dicts() == [
            {"reference": "refA", "cluster_id": 0, "read_count": 1}
        ]
        assert f"{name}: 1 references -> 1 clusters" in output
        assert "cluster 0: refA (1 reads)" in output
    assert (working_dir / "clusters" / "index.html").is_file()

    params_path = working_dir / "clusters" / "params.toml"
    assert params_path.is_file()
    with params_path.open("rb") as handle:
        document = tomllib.load(handle)
    assert document["command"] == f"whichref {' '.join(argv)}"
    assert document["parameters"]["cluster_method"] == "size-filtering"
    assert document["parameters"]["jaccard_merge_if_gte_threshold"] == 0.8


@requires_bowtie2
@requires_samtools
def test_run_cluster_custom_title_end_to_end(tmp_path: Path) -> None:
    rng = random.Random(4)
    reference_seq = "".join(rng.choice("ACGT") for _ in range(200))
    read_seq = reference_seq[20:70]

    reference = tmp_path / "ref.fasta"
    reference.write_text(f">refA\n{reference_seq}\n")
    reads1 = tmp_path / "reads.fastq"
    reads1.write_text(f"@read1\n{read_seq}\n+\n{'I' * len(read_seq)}\n")

    working_dir = tmp_path / "out"
    _build_merged_alignments(
        aligner_names=["bowtie2"],
        reference=reference,
        reads1=reads1,
        reads2=None,
        working_dir=working_dir,
        threads=1,
        threshold_overrides={},
    )

    argv = [
        "cluster",
        "--working-dir",
        str(working_dir),
        "--title",
        "Patient 42",
    ]
    run_cluster(build_parser().parse_args(argv))

    html = (working_dir / "clusters" / "index.html").read_text()
    assert "<title>Patient 42</title>" in html
    assert "<h1>Patient 42</h1>" in html
    assert "whichref: cluster" not in html


@requires_bowtie2
@requires_bwa
@requires_samtools
def test_run_cluster_rejects_rerun_without_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = random.Random(17)
    reference_seq = "".join(rng.choice("ACGT") for _ in range(200))
    read_seq = reference_seq[20:70]

    reference = tmp_path / "ref.fasta"
    reference.write_text(f">refA\n{reference_seq}\n")
    reads1 = tmp_path / "reads.fastq"
    reads1.write_text(f"@read1\n{read_seq}\n+\n{'I' * len(read_seq)}\n")

    working_dir = tmp_path / "out"
    _build_merged_alignments(
        aligner_names=["bowtie2"],
        reference=reference,
        reads1=reads1,
        reads2=None,
        working_dir=working_dir,
        threads=1,
        threshold_overrides={},
    )

    argv = ["cluster", "--working-dir", str(working_dir)]
    run_cluster(build_parser().parse_args(argv))
    capsys.readouterr()

    with pytest.raises(SystemExit):
        run_cluster(build_parser().parse_args(argv))
    assert "--force" in capsys.readouterr().err

    force_argv = [*argv, "--force"]
    run_cluster(build_parser().parse_args(force_argv))  # does not raise


@requires_bowtie2
@requires_bwa
@requires_samtools
def test_run_cluster_generates_heatmap_for_related_references(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = random.Random(123)
    ref_a = "".join(rng.choice("ACGT") for _ in range(300))
    ref_b = list(ref_a)
    ref_b[150] = "A" if ref_b[150] != "A" else "C"
    ref_b = "".join(ref_b)
    ref_c = "".join(rng.choice("ACGT") for _ in range(300))

    reference = tmp_path / "ref.fasta"
    reference.write_text(f">refA\n{ref_a}\n>refB\n{ref_b}\n>refC\n{ref_c}\n")

    reads = []
    for i in range(5):
        start = 10 + i * 20
        reads.append((f"shared{i}", ref_a[start : start + 50]))
    for i in range(5):
        start = 10 + i * 20
        reads.append((f"uniqueC{i}", ref_c[start : start + 50]))
    reads1 = tmp_path / "reads.fastq"
    with reads1.open("w") as handle:
        for read_name, seq in reads:
            handle.write(f"@{read_name}\n{seq}\n+\n{'I' * len(seq)}\n")

    working_dir = tmp_path / "out"
    _build_merged_alignments(
        aligner_names=["bowtie2"],
        reference=reference,
        reads1=reads1,
        reads2=None,
        working_dir=working_dir,
        threads=1,
        threshold_overrides={},
    )
    capsys.readouterr()

    args = build_parser().parse_args(["cluster", "--working-dir", str(working_dir)])
    run_cluster(args)

    output = capsys.readouterr().out
    assert "bowtie2: 3 references -> 2 clusters" in output

    clusters_dir = working_dir / "clusters"
    heatmaps_dir = clusters_dir / "jaccard-heatmaps"
    heatmap_paths = sorted(heatmaps_dir.glob("bowtie2_cluster*.png"))
    assert len(heatmap_paths) == 1
    assert heatmap_paths[0].stat().st_size > 0

    coverage_dir = clusters_dir / "coverage-dot-plots"
    for ref in ("refA", "refB", "refC"):
        assert (coverage_dir / f"bowtie2_{ref}.html").is_file()
        assert (coverage_dir / f"bowtie2_{ref}.png").is_file()

    report_html = (clusters_dir / "index.html").read_text()
    assert f"jaccard-heatmaps/{heatmap_paths[0].name}" in report_html
    assert "refA" in report_html
    assert "refB" in report_html
    assert "refC" in report_html
    assert "coverage-dot-plots/bowtie2_refA.html" in report_html


@requires_bowtie2
@requires_bwa
@requires_samtools
def test_run_cluster_quiet_suppresses_all_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = random.Random(99)
    reference_seq = "".join(rng.choice("ACGT") for _ in range(200))
    read_seq = reference_seq[20:70]

    reference = tmp_path / "ref.fasta"
    reference.write_text(f">refA\n{reference_seq}\n")
    reads1 = tmp_path / "reads.fastq"
    reads1.write_text(f"@read1\n{read_seq}\n+\n{'I' * len(read_seq)}\n")

    working_dir = tmp_path / "out"
    _build_merged_alignments(
        aligner_names=["bowtie2"],
        reference=reference,
        reads1=reads1,
        reads2=None,
        working_dir=working_dir,
        threads=1,
        threshold_overrides={},
    )
    capsys.readouterr()

    args = build_parser().parse_args(
        ["cluster", "--working-dir", str(working_dir), "--quiet"]
    )
    run_cluster(args)

    assert capsys.readouterr().out == ""
    # --quiet only suppresses printing; the actual output is unaffected.
    assert (working_dir / "clusters" / "bowtie2.parquet").is_file()
    assert (working_dir / "clusters" / "index.html").is_file()


@requires_bowtie2
@requires_bwa
@requires_samtools
def test_run_cluster_with_reference_metadata(tmp_path: Path) -> None:
    rng = random.Random(7)
    reference_seq = "".join(rng.choice("ACGT") for _ in range(200))
    read_seq = reference_seq[20:70]

    reference = tmp_path / "ref.fasta"
    reference.write_text(f">refA extra description text\n{reference_seq}\n")
    reads1 = tmp_path / "reads.fastq"
    reads1.write_text(f"@read1\n{read_seq}\n+\n{'I' * len(read_seq)}\n")

    working_dir = tmp_path / "out"
    _build_merged_alignments(
        aligner_names=["bowtie2"],
        reference=reference,
        reads1=reads1,
        reads2=None,
        working_dir=working_dir,
        threads=1,
        threshold_overrides={},
    )

    metadata_path = tmp_path / "metadata.tsv"
    metadata_path.write_text("id\tspecies\tgenome_size\nrefA\tE. coli\t4600000\n")

    args = build_parser().parse_args(
        [
            "cluster",
            "--working-dir",
            str(working_dir),
            "--reference-metadata",
            str(metadata_path),
            "--quiet",
        ]
    )
    run_cluster(args)

    html = (working_dir / "clusters" / "index.html").read_text()
    assert "<th rowspan=\"2\">species</th>" in html
    assert "<th rowspan=\"2\">genome_size</th>" in html
    assert "<td>E. coli</td>" in html
    assert '<td class="mono">4600000</td>' in html

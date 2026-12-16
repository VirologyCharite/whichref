from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import polars as pl
import pytest

from whichref.clustering import (
    _format_subtractions,
    _safe_filename_component,
    cluster_by_size_filtering,
    load_reference_read_sets,
    run_clustering,
    write_clusters_parquet,
)

requires_samtools = pytest.mark.skipif(
    shutil.which("samtools") is None, reason="samtools not installed"
)


def _write_bam_header(bam_path: Path, reference_names: list[str]) -> None:
    bam_path.parent.mkdir(parents=True, exist_ok=True)
    header = "@HD\tVN:1.6\n" + "".join(
        f"@SQ\tSN:{name}\tLN:100\n" for name in reference_names
    )
    subprocess.run(
        ["samtools", "view", "-b", "-o", str(bam_path), "-"],
        input=header,
        text=True,
        check=True,
    )


def _png_width(path: Path) -> int:
    """The pixel width from a PNG's IHDR chunk, with no extra dependency."""
    data = path.read_bytes()
    return int.from_bytes(data[16:20], "big")


def test_format_subtractions_empty() -> None:
    assert _format_subtractions({}) == ""


def test_format_subtractions_single_cluster() -> None:
    assert _format_subtractions({0: 3024}) == "3,024: all by cluster 0"


def test_format_subtractions_multiple_clusters() -> None:
    assert _format_subtractions({2: 5, 0: 3}) == "8: 3 by cluster 0, 5 by cluster 2"


def test_format_subtractions_formats_large_counts_with_commas() -> None:
    assert (
        _format_subtractions({2: 5000, 0: 300000})
        == "305,000: 300,000 by cluster 0, 5,000 by cluster 2"
    )


def test_load_reference_read_sets(tmp_path: Path) -> None:
    parquet_path = tmp_path / "bowtie2.parquet"
    pl.DataFrame(
        {
            "read_id": ["r1", "r1", "r2", "r1"],
            "mate": [1, 1, 1, 2],
            "reference": ["refA", "refB", "refA", "refA"],
            "score": [50, 45, 50, 50],
            "ref_start": [1, 1, 1, 1],
            "ref_end": [50, 50, 50, 50],
        }
    ).write_parquet(parquet_path)

    read_sets = load_reference_read_sets(parquet_path)

    assert read_sets == {
        "refA": frozenset({"r1", "r2"}),
        "refB": frozenset({"r1"}),
    }


def test_identical_read_sets_merge() -> None:
    read_sets = {
        "refA": frozenset({"r1", "r2", "r3", "r4"}),
        "refB": frozenset({"r1", "r2", "r3", "r4"}),
    }
    cluster_of, _ = cluster_by_size_filtering(read_sets, merge_threshold=0.8)
    assert cluster_of["refA"] == cluster_of["refB"]


def test_disjoint_read_sets_do_not_merge() -> None:
    read_sets = {
        "refA": frozenset({"r1", "r2", "r3", "r4"}),
        "refB": frozenset({"r5", "r6", "r7", "r8"}),
    }
    cluster_of, _ = cluster_by_size_filtering(read_sets, merge_threshold=0.8)
    assert cluster_of["refA"] != cluster_of["refB"]


def test_every_reference_gets_a_cluster() -> None:
    read_sets = {
        "refA": frozenset({"r1", "r2", "r3", "r4"}),
        "refB": frozenset({"r1", "r2", "r3"}),
        "refC": frozenset({"r9"}),
    }
    cluster_of, _ = cluster_by_size_filtering(read_sets, merge_threshold=0.8)
    assert set(cluster_of) == {"refA", "refB", "refC"}


def test_below_merge_threshold_reference_does_not_merge_but_is_not_dropped() -> None:
    # refB overlaps refA with Jaccard 3/5 = 0.6, below merge (0.8), so it
    # must be examined (its size-ratio bound of 4/4 = 1.0 is well above
    # merge_threshold) but should not merge.
    read_sets = {
        "refA": frozenset({"r1", "r2", "r3", "r4"}),
        "refB": frozenset({"r1", "r2", "r3", "r5"}),
    }
    cluster_of, _ = cluster_by_size_filtering(read_sets, merge_threshold=0.8)
    assert cluster_of["refA"] != cluster_of["refB"]
    assert set(cluster_of) == {"refA", "refB"}


def test_early_stop_does_not_examine_references_below_bound() -> None:
    # refA has 100 reads; refB shares none of them but has only 10 reads of
    # its own, giving a bound of 10/100 = 0.1, below merge_threshold (0.8).
    # Its Jaccard with refA is 0 regardless, so the result is the same as
    # if it had been skipped by the bound -- this just exercises that path.
    read_sets = {
        "refA": frozenset(f"a{i}" for i in range(100)),
        "refB": frozenset(f"b{i}" for i in range(10)),
    }
    cluster_of, _ = cluster_by_size_filtering(read_sets, merge_threshold=0.8)
    assert cluster_of["refA"] != cluster_of["refB"]


def test_subtract_reduces_later_read_sets_and_records_subtractions() -> None:
    read_sets = {
        "refA": frozenset(f"a{i}" for i in range(10)),
        "refB": frozenset([f"a{i}" for i in range(5)] + [f"x{i}" for i in range(5)]),
        "refC": frozenset(f"y{i}" for i in range(3)),
    }
    cluster_of, subtractions = cluster_by_size_filtering(
        read_sets, merge_threshold=0.8, subtract=True
    )

    assert cluster_of["refA"] != cluster_of["refB"]
    assert cluster_of["refB"] != cluster_of["refC"]
    assert subtractions == {"refB": {cluster_of["refA"]: 5}}
    assert read_sets["refB"] == frozenset(f"x{i}" for i in range(5))
    assert read_sets["refA"] == frozenset(f"a{i}" for i in range(10))
    assert read_sets["refC"] == frozenset(f"y{i}" for i in range(3))


def test_subtract_disabled_leaves_read_sets_unchanged() -> None:
    read_sets = {
        "refA": frozenset(f"a{i}" for i in range(10)),
        "refB": frozenset([f"a{i}" for i in range(5)] + [f"x{i}" for i in range(5)]),
    }
    original_refB = read_sets["refB"]
    cluster_of, subtractions = cluster_by_size_filtering(
        read_sets, merge_threshold=0.8, subtract=False
    )
    assert subtractions == {}
    assert read_sets["refB"] == original_refB
    assert cluster_of["refA"] != cluster_of["refB"]


def test_write_clusters_parquet(tmp_path: Path) -> None:
    read_sets = {
        "refA": frozenset({"r1", "r2"}),
        "refB": frozenset({"r1"}),
    }
    cluster_of = {"refA": 0, "refB": 1}
    output_path = tmp_path / "out" / "bowtie2.parquet"
    write_clusters_parquet(read_sets, cluster_of, output_path)

    frame = pl.read_parquet(output_path).sort("reference")
    assert frame.to_dicts() == [
        {"reference": "refA", "cluster_id": 0, "read_count": 2},
        {"reference": "refB", "cluster_id": 1, "read_count": 1},
    ]


@pytest.mark.parametrize("merge_threshold", [0.5, 0.8, 1.0])
def test_merge_threshold_boundary_is_inclusive(merge_threshold: float) -> None:
    # Jaccard(refA, refB) is exactly 0.5 (2 shared / 4 total).
    read_sets = {
        "refA": frozenset({"r1", "r2", "r3"}),
        "refB": frozenset({"r1", "r2", "r4"}),
    }
    cluster_of, _ = cluster_by_size_filtering(
        read_sets, merge_threshold=merge_threshold
    )
    merged = cluster_of["refA"] == cluster_of["refB"]
    assert merged == (merge_threshold <= 0.5)


def test_bound_exactly_at_merge_threshold_is_still_examined() -> None:
    # refB's 2 reads are a subset of refA's 4, so its cheap bound (2/4 =
    # 0.5) exactly equals merge_threshold. The early-stop check uses a
    # strict "<", so this knife-edge case is still examined rather than
    # skipped, and its real Jaccard (also exactly 0.5, since refB's reads
    # are fully contained in refA's) does qualify for a merge.
    read_sets = {
        "refA": frozenset({"r1", "r2", "r3", "r4"}),
        "refB": frozenset({"r1", "r2"}),
    }
    cluster_of, _ = cluster_by_size_filtering(read_sets, merge_threshold=0.5)
    assert cluster_of["refA"] == cluster_of["refB"]


@requires_samtools
def test_run_clustering(tmp_path: Path) -> None:
    alignments_dir = tmp_path / "alignments"
    (alignments_dir / "bowtie2").mkdir(parents=True)
    pl.DataFrame(
        {
            "read_id": ["r1", "r2", "r3", "r4"],
            "mate": [1, 1, 1, 1],
            "reference": ["refA", "refA", "refB", "refB"],
            "score": [50, 50, 50, 50],
            "ref_start": [1, 1, 1, 1],
            "ref_end": [50, 50, 50, 50],
        }
    ).write_parquet(alignments_dir / "bowtie2" / "bowtie2.parquet")
    _write_bam_header(
        alignments_dir / "bowtie2" / "bowtie2.bam",
        ["refA", "refB", "refZ"],
    )
    clusters_dir = tmp_path / "clusters"

    result = run_clustering(
        aligner_names=["bowtie2"],
        alignments_dir=alignments_dir,
        clusters_dir=clusters_dir,
        cluster_method="size-filtering",
        merge_threshold=0.8,
    )

    summary = result["bowtie2"]
    assert summary["references"] == 2
    assert summary["clusters"] == 2
    assert summary["parquet_path"] == clusters_dir / "bowtie2.parquet"
    assert (clusters_dir / "bowtie2.parquet").is_file()

    all_members = {
        member["reference"]: member
        for detail in summary["details"]
        for member in detail["members"]
    }
    assert set(all_members) == {"refA", "refB"}
    for ref in ("refA", "refB"):
        member = all_members[ref]
        assert member["read_count"] == 2
        assert member["subtractions"] == ""
        assert member["coverage_plot_path"].is_file()
        assert member["coverage_thumbnail_path"].is_file()
        # Both reads span 1-50 on a 100bp reference (LN:100 in the test
        # header): depth 2 for positions 1-50, depth 0 for 51-100.
        assert member["coverage_breadth"] == 50.0
        assert member["coverage_min"] == 0
        assert member["coverage_max"] == 2
        assert member["coverage_mean"] == 1.0
        assert member["coverage_median"] == 1.0
        assert member["coverage_sd"] == 1.0
    # Both clusters are singletons here, so no heatmap is generated.
    assert all(detail["heatmap_path"] is None for detail in summary["details"])
    assert summary["zero_after_subtraction"] == []
    assert summary["unmatched"] == ["refZ"]


@requires_samtools
def test_run_clustering_generates_heatmap_for_multi_member_cluster(
    tmp_path: Path,
) -> None:
    alignments_dir = tmp_path / "alignments"
    (alignments_dir / "bowtie2").mkdir(parents=True)
    pl.DataFrame(
        {
            "read_id": ["r1", "r2", "r3", "r4"],
            "mate": [1, 1, 1, 1],
            "reference": ["refA", "refA", "refB", "refB"],
            "score": [50, 50, 50, 50],
            "ref_start": [1, 1, 1, 1],
            "ref_end": [50, 50, 50, 50],
        }
    ).write_parquet(alignments_dir / "bowtie2" / "bowtie2.parquet")
    _write_bam_header(alignments_dir / "bowtie2" / "bowtie2.bam", ["refA", "refB"])
    clusters_dir = tmp_path / "clusters"

    result = run_clustering(
        aligner_names=["bowtie2"],
        alignments_dir=alignments_dir,
        clusters_dir=clusters_dir,
        cluster_method="size-filtering",
        merge_threshold=0.0,
    )

    summary = result["bowtie2"]
    assert summary["clusters"] == 1
    (detail,) = summary["details"]
    assert len(detail["members"]) == 2
    expected_path = (
        clusters_dir / "jaccard-heatmaps" / f"bowtie2_cluster{detail['cluster_id']}.png"
    )
    assert detail["heatmap_path"] == expected_path
    assert detail["heatmap_path"].is_file()
    for member in detail["members"]:
        assert member["coverage_plot_path"] == (
            clusters_dir / "coverage-dot-plots" / f"bowtie2_{member['reference']}.html"
        )
        assert member["coverage_plot_path"].is_file()
        assert member["coverage_thumbnail_path"].is_file()


@requires_samtools
def test_run_clustering_cluster_zero_gets_single_heatmap_others_get_pair(
    tmp_path: Path,
) -> None:
    # refA/refB (10 reads each, Jaccard 0.67) form the larger, first
    # cluster (cluster_id 0). refC/refD (4 reads each, Jaccard 0.6) form a
    # later cluster, sharing no reads at all with refA/refB. Neither
    # cluster actually has anything subtracted, but cluster_id 0 can never
    # have subtraction even in principle, so only its heatmap should be a
    # single panel.
    pairs = (
        [(f"a{i}", "refA") for i in range(10)]
        + [(f"a{i}", "refB") for i in range(8)]
        + [("b0", "refB"), ("b1", "refB")]
        + [(f"c{i}", "refC") for i in range(4)]
        + [("c0", "refD"), ("c1", "refD"), ("c2", "refD"), ("d0", "refD")]
    )
    read_ids = [read_id for read_id, _ in pairs]
    references = [reference for _, reference in pairs]
    alignments_dir = tmp_path / "alignments"
    (alignments_dir / "bowtie2").mkdir(parents=True)
    pl.DataFrame(
        {
            "read_id": read_ids,
            "mate": [1] * len(read_ids),
            "reference": references,
            "score": [50] * len(read_ids),
            "ref_start": [1] * len(read_ids),
            "ref_end": [50] * len(read_ids),
        }
    ).write_parquet(alignments_dir / "bowtie2" / "bowtie2.parquet")
    _write_bam_header(
        alignments_dir / "bowtie2" / "bowtie2.bam", ["refA", "refB", "refC", "refD"]
    )
    clusters_dir = tmp_path / "clusters"

    result = run_clustering(
        aligner_names=["bowtie2"],
        alignments_dir=alignments_dir,
        clusters_dir=clusters_dir,
        cluster_method="size-filtering",
        merge_threshold=0.5,
    )

    details = result["bowtie2"]["details"]
    assert len(details) == 2
    details_by_id = {detail["cluster_id"]: detail for detail in details}
    assert details_by_id[0]["heatmap_path"] is not None
    assert details_by_id[1]["heatmap_path"] is not None

    width_cluster0 = _png_width(details_by_id[0]["heatmap_path"])
    width_cluster1 = _png_width(details_by_id[1]["heatmap_path"])
    # The non-zero cluster's heatmap is a side-by-side pair (original +
    # after-subtraction panels), so it's roughly twice as wide.
    assert width_cluster1 > width_cluster0 * 1.5


@requires_samtools
def test_run_clustering_with_subtraction(tmp_path: Path) -> None:
    alignments_dir = tmp_path / "alignments"
    (alignments_dir / "bowtie2").mkdir(parents=True)

    read_ids = [f"a{i}" for i in range(10)] + [f"a{i}" for i in range(5)]
    read_ids += [f"b{i}" for i in range(4)] + [f"c{i}" for i in range(3)]
    references = ["refA"] * 10 + ["refB"] * 5 + ["refB"] * 4 + ["refC"] * 3
    pl.DataFrame(
        {
            "read_id": read_ids,
            "mate": [1] * len(read_ids),
            "reference": references,
            "score": [50] * len(read_ids),
            "ref_start": [1] * len(read_ids),
            "ref_end": [50] * len(read_ids),
        }
    ).write_parquet(alignments_dir / "bowtie2" / "bowtie2.parquet")
    _write_bam_header(
        alignments_dir / "bowtie2" / "bowtie2.bam",
        ["refA", "refB", "refC"],
    )
    clusters_dir = tmp_path / "clusters"

    result = run_clustering(
        aligner_names=["bowtie2"],
        alignments_dir=alignments_dir,
        clusters_dir=clusters_dir,
        cluster_method="size-filtering",
        merge_threshold=0.8,
        subtract=True,
    )

    summary = result["bowtie2"]
    assert summary["clusters"] == 3
    members_by_ref = {
        member["reference"]: member
        for detail in summary["details"]
        for member in detail["members"]
    }
    assert members_by_ref["refA"]["read_count"] == 10
    assert members_by_ref["refA"]["original_read_count"] == 10
    assert members_by_ref["refA"]["subtractions"] == ""
    assert members_by_ref["refB"]["read_count"] == 4
    assert members_by_ref["refB"]["original_read_count"] == 9
    expected_subtraction = "5: all by cluster 0"
    assert members_by_ref["refB"]["subtractions"] == expected_subtraction
    assert members_by_ref["refC"]["read_count"] == 3
    assert members_by_ref["refC"]["original_read_count"] == 3
    assert members_by_ref["refC"]["subtractions"] == ""

    # refB lost 5 of its original 9 reads to cluster 0: its own "original"
    # coverage (9 reads, all spanning 1-50 on a 100bp reference) must differ
    # from its "surviving" coverage (only the remaining 4).
    ref_b = members_by_ref["refB"]
    assert ref_b["coverage_min"] == 0
    assert ref_b["coverage_max"] == 4
    assert ref_b["coverage_mean"] == 2.0
    assert ref_b["coverage_breadth"] == 50.0
    assert ref_b["original_coverage_min"] == 0
    assert ref_b["original_coverage_max"] == 9
    assert ref_b["original_coverage_mean"] == 4.5
    assert ref_b["original_coverage_breadth"] == 50.0

    details_by_ref = {
        member["reference"]: detail
        for detail in summary["details"]
        for member in detail["members"]
    }
    assert details_by_ref["refA"]["total_reads"] == 10
    assert details_by_ref["refA"]["total_reads_original"] == 10
    assert details_by_ref["refB"]["total_reads"] == 4
    assert details_by_ref["refB"]["total_reads_original"] == 9
    assert details_by_ref["refC"]["total_reads"] == 3
    assert details_by_ref["refC"]["total_reads_original"] == 3


@requires_samtools
def test_run_clustering_excludes_zero_read_references_from_clusters(
    tmp_path: Path,
) -> None:
    alignments_dir = tmp_path / "alignments"
    (alignments_dir / "bowtie2").mkdir(parents=True)
    # refB's reads are a strict subset of refA's -> fully subtracted away.
    read_ids = [f"a{i}" for i in range(10)] + [f"a{i}" for i in range(5)]
    references = ["refA"] * 10 + ["refB"] * 5
    pl.DataFrame(
        {
            "read_id": read_ids,
            "mate": [1] * len(read_ids),
            "reference": references,
            "score": [50] * len(read_ids),
            "ref_start": [1] * len(read_ids),
            "ref_end": [50] * len(read_ids),
        }
    ).write_parquet(alignments_dir / "bowtie2" / "bowtie2.parquet")
    _write_bam_header(alignments_dir / "bowtie2" / "bowtie2.bam", ["refA", "refB"])
    clusters_dir = tmp_path / "clusters"

    result = run_clustering(
        aligner_names=["bowtie2"],
        alignments_dir=alignments_dir,
        clusters_dir=clusters_dir,
        cluster_method="size-filtering",
        merge_threshold=0.8,
        subtract=True,
    )

    summary = result["bowtie2"]
    assert summary["clusters"] == 1
    all_refs_in_details = {
        member["reference"]
        for detail in summary["details"]
        for member in detail["members"]
    }
    assert all_refs_in_details == {"refA"}
    assert summary["zero_after_subtraction"] == [
        {
            "reference": "refB",
            "original_read_count": 5,
            "subtractions": "5: all by cluster 0",
        }
    ]
    assert summary["unmatched"] == []


@requires_samtools
def test_run_clustering_reports_unmatched_references(tmp_path: Path) -> None:
    alignments_dir = tmp_path / "alignments"
    (alignments_dir / "bowtie2").mkdir(parents=True)
    pl.DataFrame(
        {
            "read_id": ["r1", "r2"],
            "mate": [1, 1],
            "reference": ["refA", "refA"],
            "score": [50, 50],
            "ref_start": [1, 1],
            "ref_end": [50, 50],
        }
    ).write_parquet(alignments_dir / "bowtie2" / "bowtie2.parquet")
    _write_bam_header(
        alignments_dir / "bowtie2" / "bowtie2.bam",
        ["refA", "refB", "refC"],
    )
    clusters_dir = tmp_path / "clusters"

    result = run_clustering(
        aligner_names=["bowtie2"],
        alignments_dir=alignments_dir,
        clusters_dir=clusters_dir,
        cluster_method="size-filtering",
        merge_threshold=0.8,
    )

    summary = result["bowtie2"]
    assert summary["unmatched"] == ["refB", "refC"]
    assert summary["zero_after_subtraction"] == []


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("refA", "refA"),
        ("NC_000001.1", "NC_000001.1"),
        ("../../etc/passwd", ".._.._etc_passwd"),
        ("ref/with/slashes", "ref_with_slashes"),
        ("weird name!", "weird_name_"),
    ],
)
def test_safe_filename_component(name: str, expected: str) -> None:
    assert _safe_filename_component(name) == expected


@requires_samtools
def test_run_clustering_sanitizes_reference_names_in_paths(tmp_path: Path) -> None:
    alignments_dir = tmp_path / "alignments"
    (alignments_dir / "bowtie2").mkdir(parents=True)
    reference = "../../evil"
    pl.DataFrame(
        {
            "read_id": ["r1"],
            "mate": [1],
            "reference": [reference],
            "score": [50],
            "ref_start": [1],
            "ref_end": [50],
        }
    ).write_parquet(alignments_dir / "bowtie2" / "bowtie2.parquet")
    _write_bam_header(alignments_dir / "bowtie2" / "bowtie2.bam", [reference])
    clusters_dir = tmp_path / "clusters"

    result = run_clustering(
        aligner_names=["bowtie2"],
        alignments_dir=alignments_dir,
        clusters_dir=clusters_dir,
        cluster_method="size-filtering",
        merge_threshold=0.8,
    )

    (detail,) = result["bowtie2"]["details"]
    (member,) = detail["members"]
    coverage_dir = clusters_dir / "coverage-dot-plots"
    assert member["coverage_plot_path"].parent == coverage_dir
    assert member["coverage_thumbnail_path"].parent == coverage_dir
    assert member["coverage_plot_path"].is_file()
    assert member["coverage_thumbnail_path"].is_file()


@requires_samtools
def test_run_clustering_prints_progress_by_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    alignments_dir = tmp_path / "alignments"
    (alignments_dir / "bowtie2").mkdir(parents=True)
    pl.DataFrame(
        {
            "read_id": ["r1", "r2", "r3", "r4"],
            "mate": [1, 1, 1, 1],
            "reference": ["refA", "refA", "refB", "refB"],
            "score": [50, 50, 50, 50],
            "ref_start": [1, 1, 1, 1],
            "ref_end": [50, 50, 50, 50],
        }
    ).write_parquet(alignments_dir / "bowtie2" / "bowtie2.parquet")
    _write_bam_header(alignments_dir / "bowtie2" / "bowtie2.bam", ["refA", "refB"])
    clusters_dir = tmp_path / "clusters"

    run_clustering(
        aligner_names=["bowtie2"],
        alignments_dir=alignments_dir,
        clusters_dir=clusters_dir,
        cluster_method="size-filtering",
        merge_threshold=0.0,
    )

    output = capsys.readouterr().out
    assert "bowtie2: clustering 2 references" in output
    assert "bowtie2: generating cluster heatmap for cluster 0" in output
    assert "bowtie2: generating reference coverage depth plot for refA" in output
    assert "bowtie2: generating reference coverage depth plot for refB" in output


@requires_samtools
def test_run_clustering_quiet_suppresses_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    alignments_dir = tmp_path / "alignments"
    (alignments_dir / "bowtie2").mkdir(parents=True)
    pl.DataFrame(
        {
            "read_id": ["r1", "r2", "r3", "r4"],
            "mate": [1, 1, 1, 1],
            "reference": ["refA", "refA", "refB", "refB"],
            "score": [50, 50, 50, 50],
            "ref_start": [1, 1, 1, 1],
            "ref_end": [50, 50, 50, 50],
        }
    ).write_parquet(alignments_dir / "bowtie2" / "bowtie2.parquet")
    _write_bam_header(alignments_dir / "bowtie2" / "bowtie2.bam", ["refA", "refB"])
    clusters_dir = tmp_path / "clusters"

    run_clustering(
        aligner_names=["bowtie2"],
        alignments_dir=alignments_dir,
        clusters_dir=clusters_dir,
        cluster_method="size-filtering",
        merge_threshold=0.0,
        quiet=True,
    )

    assert capsys.readouterr().out == ""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from whichref.clustering import (
    cluster_by_size_filtering,
    load_reference_read_sets,
    run_clustering,
    write_clusters_parquet,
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
    cluster_of = cluster_by_size_filtering(
        read_sets, merge_threshold=0.8, drop_threshold=0.5
    )
    assert cluster_of["refA"] == cluster_of["refB"]


def test_disjoint_read_sets_do_not_merge() -> None:
    read_sets = {
        "refA": frozenset({"r1", "r2", "r3", "r4"}),
        "refB": frozenset({"r5", "r6", "r7", "r8"}),
    }
    cluster_of = cluster_by_size_filtering(
        read_sets, merge_threshold=0.8, drop_threshold=0.5
    )
    assert cluster_of["refA"] != cluster_of["refB"]


def test_every_reference_gets_a_cluster() -> None:
    read_sets = {
        "refA": frozenset({"r1", "r2", "r3", "r4"}),
        "refB": frozenset({"r1", "r2", "r3"}),
        "refC": frozenset({"r9"}),
    }
    cluster_of = cluster_by_size_filtering(
        read_sets, merge_threshold=0.8, drop_threshold=0.5
    )
    assert set(cluster_of) == {"refA", "refB", "refC"}


def test_gap_zone_reference_does_not_merge_but_is_not_dropped() -> None:
    # refB overlaps refA with Jaccard 3/5 = 0.6: above drop (0.5), below
    # merge (0.8), so it must be examined but should not merge.
    read_sets = {
        "refA": frozenset({"r1", "r2", "r3", "r4"}),
        "refB": frozenset({"r1", "r2", "r3", "r5"}),
    }
    cluster_of = cluster_by_size_filtering(
        read_sets, merge_threshold=0.8, drop_threshold=0.5
    )
    assert cluster_of["refA"] != cluster_of["refB"]
    assert set(cluster_of) == {"refA", "refB"}


def test_early_stop_does_not_examine_references_below_bound() -> None:
    # refA has 100 reads; refB shares none of them but has only 10 reads of
    # its own, giving a bound of 10/100 = 0.1, below drop_threshold (0.5).
    # Its Jaccard with refA is 0 regardless, so the result is the same as
    # if it had been skipped by the bound -- this just exercises that path.
    read_sets = {
        "refA": frozenset(f"a{i}" for i in range(100)),
        "refB": frozenset(f"b{i}" for i in range(10)),
    }
    cluster_of = cluster_by_size_filtering(
        read_sets, merge_threshold=0.8, drop_threshold=0.5
    )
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
    cluster_of = cluster_by_size_filtering(
        read_sets, merge_threshold=merge_threshold, drop_threshold=0.0
    )
    merged = cluster_of["refA"] == cluster_of["refB"]
    assert merged == (merge_threshold <= 0.5)


def test_run_clustering(tmp_path: Path) -> None:
    alignments_dir = tmp_path / "alignments"
    alignments_dir.mkdir()
    pl.DataFrame(
        {
            "read_id": ["r1", "r2", "r3", "r4"],
            "mate": [1, 1, 1, 1],
            "reference": ["refA", "refA", "refB", "refB"],
            "score": [50, 50, 50, 50],
            "ref_start": [1, 1, 1, 1],
            "ref_end": [50, 50, 50, 50],
        }
    ).write_parquet(alignments_dir / "bowtie2.parquet")
    clusters_dir = tmp_path / "clusters"

    result = run_clustering(
        aligner_names=["bowtie2"],
        alignments_dir=alignments_dir,
        clusters_dir=clusters_dir,
        cluster_method="size-filtering",
        merge_threshold=0.8,
        drop_threshold=0.5,
    )

    summary = result["bowtie2"]
    assert summary["references"] == 2
    assert summary["clusters"] == 2
    assert summary["parquet_path"] == clusters_dir / "bowtie2.parquet"
    assert (clusters_dir / "bowtie2.parquet").is_file()

    all_members = [
        member for detail in summary["details"] for member in detail["members"]
    ]
    assert sorted(all_members, key=lambda m: m["reference"]) == [
        {"reference": "refA", "read_count": 2},
        {"reference": "refB", "read_count": 2},
    ]
    # Both clusters are singletons here, so no heatmap is generated.
    assert all(detail["heatmap_path"] is None for detail in summary["details"])


def test_run_clustering_generates_heatmap_for_multi_member_cluster(
    tmp_path: Path,
) -> None:
    alignments_dir = tmp_path / "alignments"
    alignments_dir.mkdir()
    pl.DataFrame(
        {
            "read_id": ["r1", "r2", "r3", "r4"],
            "mate": [1, 1, 1, 1],
            "reference": ["refA", "refA", "refB", "refB"],
            "score": [50, 50, 50, 50],
            "ref_start": [1, 1, 1, 1],
            "ref_end": [50, 50, 50, 50],
        }
    ).write_parquet(alignments_dir / "bowtie2.parquet")
    clusters_dir = tmp_path / "clusters"

    result = run_clustering(
        aligner_names=["bowtie2"],
        alignments_dir=alignments_dir,
        clusters_dir=clusters_dir,
        cluster_method="size-filtering",
        merge_threshold=0.0,
        drop_threshold=0.0,
    )

    summary = result["bowtie2"]
    assert summary["clusters"] == 1
    (detail,) = summary["details"]
    assert len(detail["members"]) == 2
    expected_path = clusters_dir / f"bowtie2_cluster{detail['cluster_id']}.png"
    assert detail["heatmap_path"] == expected_path
    assert detail["heatmap_path"].is_file()

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import polars as pl

from whichref.plots import write_jaccard_heatmap


class ClusterMember(TypedDict):
    reference: str
    read_count: int


class ClusterDetail(TypedDict):
    cluster_id: int
    members: list[ClusterMember]
    heatmap_path: Path | None
    total_reads: int


class ClusterSummary(TypedDict):
    references: int
    clusters: int
    parquet_path: Path
    details: list[ClusterDetail]


ClusterResult = dict[str, ClusterSummary]


def load_reference_read_sets(parquet_path: Path) -> dict[str, frozenset[str]]:
    """Map each reference to the distinct set of read ids that matched it."""
    frame = pl.read_parquet(parquet_path, columns=["reference", "read_id"]).unique()
    grouped = frame.group_by("reference").agg(pl.col("read_id"))
    return {
        row["reference"]: frozenset(row["read_id"])
        for row in grouped.iter_rows(named=True)
    }


def cluster_by_size_filtering(
    read_sets: dict[str, frozenset[str]],
    merge_threshold: float,
    drop_threshold: float,
) -> dict[str, int]:
    """Greedily cluster references by Jaccard similarity of their read sets.

    References are scanned in decreasing order of read count. Once a
    candidate's read count is so small that even an upper bound on its
    Jaccard similarity to the cluster-so-far (read_count / union_size)
    falls to or below drop_threshold, every remaining (smaller) candidate
    is guaranteed to fall below it too, so scanning stops there.
    """
    remaining = sorted(read_sets, key=lambda ref: len(read_sets[ref]), reverse=True)
    cluster_of: dict[str, int] = {}
    next_cluster_id = 0

    while remaining:
        seed = remaining.pop(0)
        cluster_id = next_cluster_id
        next_cluster_id += 1
        cluster_of[seed] = cluster_id
        union_reads = set(read_sets[seed])

        still_remaining: list[str] = []
        for index, candidate in enumerate(remaining):
            candidate_reads = read_sets[candidate]
            bound = len(candidate_reads) / len(union_reads) if union_reads else 0.0
            if bound <= drop_threshold:
                still_remaining.extend(remaining[index:])
                break
            intersection_size = len(union_reads & candidate_reads)
            union_size = len(union_reads) + len(candidate_reads) - intersection_size
            jaccard = intersection_size / union_size if union_size else 0.0
            if jaccard >= merge_threshold:
                cluster_of[candidate] = cluster_id
                union_reads |= candidate_reads
            else:
                still_remaining.append(candidate)
        remaining = still_remaining

    return cluster_of


CLUSTER_METHODS = {
    "size-filtering": cluster_by_size_filtering,
}

DEFAULT_CLUSTER_METHOD = "size-filtering"


def write_clusters_parquet(
    read_sets: dict[str, frozenset[str]],
    cluster_of: dict[str, int],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    references = list(cluster_of)
    frame = pl.DataFrame(
        {
            "reference": references,
            "cluster_id": pl.Series(
                [cluster_of[ref] for ref in references], dtype=pl.Int32
            ),
            "read_count": pl.Series(
                [len(read_sets[ref]) for ref in references], dtype=pl.Int64
            ),
        }
    )
    frame.write_parquet(output_path)


def _build_cluster_details(
    aligner_name: str,
    read_sets: dict[str, frozenset[str]],
    cluster_of: dict[str, int],
    clusters_dir: Path,
) -> list[ClusterDetail]:
    members_by_cluster: dict[int, list[str]] = {}
    for reference, cluster_id in cluster_of.items():
        members_by_cluster.setdefault(cluster_id, []).append(reference)

    details: list[ClusterDetail] = []
    for cluster_id, members in sorted(members_by_cluster.items()):
        members_sorted = sorted(
            members, key=lambda ref: len(read_sets[ref]), reverse=True
        )
        heatmap_path: Path | None = None
        if len(members_sorted) >= 2:
            heatmap_path = clusters_dir / f"{aligner_name}_cluster{cluster_id}.png"
            write_jaccard_heatmap(members_sorted, read_sets, heatmap_path)
        member_read_sets = (read_sets[ref] for ref in members_sorted)
        total_reads = len(frozenset().union(*member_read_sets))
        details.append(
            {
                "cluster_id": cluster_id,
                "members": [
                    {"reference": ref, "read_count": len(read_sets[ref])}
                    for ref in members_sorted
                ],
                "heatmap_path": heatmap_path,
                "total_reads": total_reads,
            }
        )
    return details


def run_clustering(
    aligner_names: list[str],
    alignments_dir: Path,
    clusters_dir: Path,
    cluster_method: str,
    merge_threshold: float,
    drop_threshold: float,
) -> ClusterResult:
    cluster_fn = CLUSTER_METHODS[cluster_method]
    result: ClusterResult = {}
    for name in aligner_names:
        read_sets = load_reference_read_sets(alignments_dir / f"{name}.parquet")
        cluster_of = cluster_fn(read_sets, merge_threshold, drop_threshold)
        output_path = clusters_dir / f"{name}.parquet"
        write_clusters_parquet(read_sets, cluster_of, output_path)
        details = _build_cluster_details(name, read_sets, cluster_of, clusters_dir)
        result[name] = {
            "references": len(read_sets),
            "clusters": len(details),
            "parquet_path": output_path,
            "details": details,
        }
    return result

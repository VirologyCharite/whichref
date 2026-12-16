from __future__ import annotations

import re
from pathlib import Path
from typing import TypedDict

import polars as pl

from whichref.plots import (
    compute_depth_array,
    coverage_statistics,
    write_coverage_dot_plot,
    write_coverage_thumbnail,
    write_jaccard_heatmap,
    write_jaccard_heatmap_pair,
)
from whichref.sam import read_header_reference_lengths, read_header_reference_names


class ClusterMember(TypedDict):
    reference: str
    read_count: int
    original_read_count: int
    subtractions: str
    coverage_breadth: float
    coverage_min: int
    coverage_max: int
    coverage_mean: float
    coverage_median: float
    coverage_sd: float
    original_coverage_breadth: float
    original_coverage_min: int
    original_coverage_max: int
    original_coverage_mean: float
    original_coverage_median: float
    original_coverage_sd: float
    coverage_plot_path: Path
    coverage_thumbnail_path: Path


class ClusterDetail(TypedDict):
    cluster_id: int
    members: list[ClusterMember]
    heatmap_path: Path | None
    total_reads: int
    total_reads_original: int


class ZeroReadEntry(TypedDict):
    reference: str
    original_read_count: int
    subtractions: str


class ClusterSummary(TypedDict):
    references: int
    clusters: int
    parquet_path: Path
    details: list[ClusterDetail]
    zero_after_subtraction: list[ZeroReadEntry]
    unmatched: list[str]


ClusterResult = dict[str, ClusterSummary]


def load_reference_read_sets(parquet_path: Path) -> dict[str, frozenset[str]]:
    """Map each reference to the distinct set of read ids that matched it."""
    frame = pl.read_parquet(parquet_path, columns=["reference", "read_id"]).unique()
    grouped = frame.group_by("reference").agg(pl.col("read_id"))
    return {
        row["reference"]: frozenset(row["read_id"])
        for row in grouped.iter_rows(named=True)
    }


def load_reference_spans(parquet_path: Path) -> dict[str, list[tuple[str, int, int]]]:
    """Map each reference to its (read_id, ref_start, ref_end) alignment rows."""
    frame = pl.read_parquet(
        parquet_path, columns=["reference", "read_id", "ref_start", "ref_end"]
    )
    grouped = frame.group_by("reference").agg(
        [pl.col("read_id"), pl.col("ref_start"), pl.col("ref_end")]
    )
    return {
        row["reference"]: list(zip(row["read_id"], row["ref_start"], row["ref_end"]))
        for row in grouped.iter_rows(named=True)
    }


def cluster_by_size_filtering(
    read_sets: dict[str, frozenset[str]],
    merge_threshold: float,
    subtract: bool = True,
) -> tuple[dict[str, int], dict[str, dict[int, int]]]:
    """Greedily cluster references by Jaccard similarity of their read sets.

    References are scanned in decreasing order of read count. A candidate's
    read_count / union_size is a cheap upper bound on its true Jaccard
    similarity to the cluster-so-far (since intersection <= min(sizes) and
    union >= max(sizes)). Once that bound drops below merge_threshold, no
    remaining (smaller) candidate could possibly reach merge_threshold
    either -- union_size only grows and candidate sizes only shrink from
    here on -- so scanning stops there. Because the bound is checked with
    strict "<", a candidate whose bound lands exactly on merge_threshold is
    still examined for a real (possible) merge, rather than skipped.

    If subtract is True, once a cluster is finalized its combined read set
    is subtracted from every reference not yet assigned to a cluster, so a
    read already explained by an earlier (necessarily larger) cluster no
    longer counts as evidence for a later one. This mutates read_sets in
    place. The number of reads each such reference loses to each cluster
    is returned as `subtractions` (reference -> {cluster_id: count}).
    """
    remaining = sorted(read_sets, key=lambda ref: len(read_sets[ref]), reverse=True)
    cluster_of: dict[str, int] = {}
    subtractions: dict[str, dict[int, int]] = {}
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
            if bound < merge_threshold:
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

        if subtract:
            for reference in still_remaining:
                current_reads = read_sets[reference]
                overlap_size = len(current_reads & union_reads)
                if overlap_size:
                    subtractions.setdefault(reference, {})[cluster_id] = overlap_size
                    read_sets[reference] = current_reads - union_reads
            still_remaining.sort(key=lambda ref: len(read_sets[ref]), reverse=True)

        remaining = still_remaining

    return cluster_of, subtractions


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


_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]")


def _safe_filename_component(name: str) -> str:
    """Make a reference name safe to use as a filename component.

    Reference names come from the FASTA/SAM header and aren't guaranteed
    to be filesystem-safe, so this guards against path traversal or
    otherwise malformed output paths.
    """
    return _UNSAFE_FILENAME_CHARS.sub("_", name)


def _format_subtractions(subtracted: dict[int, int]) -> str:
    if not subtracted:
        return ""
    total = sum(subtracted.values())
    if len(subtracted) == 1:
        (cluster_id,) = subtracted
        return f"{total:,}: all by cluster {cluster_id}"
    parts = ", ".join(
        f"{count:,} by cluster {cluster_id}"
        for cluster_id, count in sorted(subtracted.items())
    )
    return f"{total:,}: {parts}"


def _build_member(
    aligner_name: str,
    ref: str,
    read_sets: dict[str, frozenset[str]],
    original_read_sets: dict[str, frozenset[str]],
    subtractions: dict[str, dict[int, int]],
    spans: dict[str, list[tuple[str, int, int]]],
    reference_lengths: dict[str, int],
    coverage_dir: Path,
    quiet: bool,
) -> ClusterMember:
    current_reads = read_sets[ref]
    ref_rows = spans.get(ref, [])
    length = reference_lengths[ref]

    surviving_spans = [
        (start, end) for read_id, start, end in ref_rows if read_id in current_reads
    ]
    original_spans = [(start, end) for _, start, end in ref_rows]
    stats = coverage_statistics(compute_depth_array(surviving_spans, length))
    original_stats = coverage_statistics(compute_depth_array(original_spans, length))

    dot_rows = [
        (read_id, start, end, read_id in current_reads)
        for read_id, start, end in ref_rows
    ]
    safe_ref = _safe_filename_component(ref)
    plot_path = coverage_dir / f"{aligner_name}_{safe_ref}.html"
    thumbnail_path = coverage_dir / f"{aligner_name}_{safe_ref}.png"
    if not quiet:
        print(f"{aligner_name}: generating reference coverage depth plot for {ref}")
    write_coverage_dot_plot(ref, dot_rows, length, plot_path)
    write_coverage_thumbnail(dot_rows, length, thumbnail_path)

    return {
        "reference": ref,
        "read_count": len(current_reads),
        "original_read_count": len(original_read_sets[ref]),
        "subtractions": _format_subtractions(subtractions.get(ref, {})),
        "coverage_breadth": stats.breadth_pct,
        "coverage_min": stats.minimum,
        "coverage_max": stats.maximum,
        "coverage_mean": stats.mean,
        "coverage_median": stats.median,
        "coverage_sd": stats.sd,
        "original_coverage_breadth": original_stats.breadth_pct,
        "original_coverage_min": original_stats.minimum,
        "original_coverage_max": original_stats.maximum,
        "original_coverage_mean": original_stats.mean,
        "original_coverage_median": original_stats.median,
        "original_coverage_sd": original_stats.sd,
        "coverage_plot_path": plot_path,
        "coverage_thumbnail_path": thumbnail_path,
    }


def _build_cluster_details(
    aligner_name: str,
    read_sets: dict[str, frozenset[str]],
    original_read_sets: dict[str, frozenset[str]],
    cluster_of: dict[str, int],
    subtractions: dict[str, dict[int, int]],
    spans: dict[str, list[tuple[str, int, int]]],
    reference_lengths: dict[str, int],
    heatmaps_dir: Path,
    coverage_dir: Path,
    quiet: bool,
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
            heatmap_path = heatmaps_dir / f"{aligner_name}_cluster{cluster_id}.png"
            if not quiet:
                print(
                    f"{aligner_name}: generating cluster heatmap for cluster "
                    f"{cluster_id} ({len(members_sorted)} references)"
                )
            if cluster_id == 0:
                # Cluster 0 is formed before any subtraction can happen (it
                # has no earlier cluster to subtract from it -- see
                # report.py's own show_subtractions check), so its original
                # and current read sets are always identical; one heatmap
                # says everything a pair would.
                write_jaccard_heatmap(members_sorted, read_sets, heatmap_path)
            else:
                write_jaccard_heatmap_pair(
                    members_sorted, original_read_sets, read_sets, heatmap_path
                )
        member_read_sets = (read_sets[ref] for ref in members_sorted)
        total_reads = len(frozenset().union(*member_read_sets))
        original_member_read_sets = (
            original_read_sets[ref] for ref in members_sorted
        )
        total_reads_original = len(frozenset().union(*original_member_read_sets))
        details.append(
            {
                "cluster_id": cluster_id,
                "members": [
                    _build_member(
                        aligner_name,
                        ref,
                        read_sets,
                        original_read_sets,
                        subtractions,
                        spans,
                        reference_lengths,
                        coverage_dir,
                        quiet,
                    )
                    for ref in members_sorted
                ],
                "heatmap_path": heatmap_path,
                "total_reads": total_reads,
                "total_reads_original": total_reads_original,
            }
        )
    return details


def run_clustering(
    aligner_names: list[str],
    alignments_dir: Path,
    clusters_dir: Path,
    cluster_method: str,
    merge_threshold: float,
    subtract: bool = True,
    quiet: bool = False,
) -> ClusterResult:
    cluster_fn = CLUSTER_METHODS[cluster_method]
    heatmaps_dir = clusters_dir / "jaccard-heatmaps"
    coverage_dir = clusters_dir / "coverage-dot-plots"
    result: ClusterResult = {}
    for name in aligner_names:
        parquet_path = alignments_dir / name / f"{name}.parquet"
        bam_path = alignments_dir / name / f"{name}.bam"
        read_sets = load_reference_read_sets(parquet_path)
        original_read_sets = dict(read_sets)
        spans = load_reference_spans(parquet_path)
        reference_lengths = read_header_reference_lengths(bam_path)
        original_read_counts = {
            ref: len(reads) for ref, reads in original_read_sets.items()
        }

        if not quiet:
            print(f"{name}: clustering {len(read_sets)} references")
        cluster_of, subtractions = cluster_fn(read_sets, merge_threshold, subtract)

        zero_after_subtraction: list[ZeroReadEntry] = sorted(
            (
                {
                    "reference": ref,
                    "original_read_count": original_read_counts[ref],
                    "subtractions": _format_subtractions(subtractions.get(ref, {})),
                }
                for ref in cluster_of
                if len(read_sets[ref]) == 0
            ),
            key=lambda entry: entry["original_read_count"],
            reverse=True,
        )
        clustered = {
            ref: cluster_id
            for ref, cluster_id in cluster_of.items()
            if len(read_sets[ref]) > 0
        }

        output_path = clusters_dir / f"{name}.parquet"
        write_clusters_parquet(read_sets, cluster_of, output_path)
        details = _build_cluster_details(
            name,
            read_sets,
            original_read_sets,
            clustered,
            subtractions,
            spans,
            reference_lengths,
            heatmaps_dir,
            coverage_dir,
            quiet,
        )

        all_reference_names = read_header_reference_names(bam_path)
        unmatched = sorted(set(all_reference_names) - set(original_read_counts))

        result[name] = {
            "references": len(read_sets),
            "clusters": len(details),
            "parquet_path": output_path,
            "details": details,
            "zero_after_subtraction": zero_after_subtraction,
            "unmatched": unmatched,
        }
    return result

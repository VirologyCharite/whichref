from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from whichref.clustering import CLUSTER_METHODS, DEFAULT_CLUSTER_METHOD, run_clustering
from whichref.params import write_params_toml
from whichref.report import write_cluster_report


def _fraction(value: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a number: {value}") from error
    if not (0.0 <= number <= 1.0):
        raise argparse.ArgumentTypeError(
            f"value must be in the range [0.0, 1.0]: {value}"
        )
    return number


def _cluster_method(value: str) -> str:
    if value not in CLUSTER_METHODS:
        valid = ", ".join(sorted(CLUSTER_METHODS))
        raise argparse.ArgumentTypeError(
            f"unknown cluster method: {value} (choose from: {valid})"
        )
    return value


def add_cluster_subcommand(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "cluster",
        help="Cluster references by similarity of their matching reads.",
        description="Cluster references by similarity of their matching reads.",
    )
    parser.add_argument(
        "--working-dir",
        required=True,
        type=Path,
        help="Directory already containing an 'alignments' subdirectory "
        "written by 'whichref align'.",
    )
    parser.add_argument(
        "--cluster-method",
        type=_cluster_method,
        default=DEFAULT_CLUSTER_METHOD,
        help=(
            f"Clustering method. Choices: {', '.join(sorted(CLUSTER_METHODS))}. "
            f"Default: {DEFAULT_CLUSTER_METHOD}."
        ),
    )
    parser.add_argument(
        "--jaccard-merge-if-gte-threshold",
        type=_fraction,
        default=0.8,
        help=(
            "Merge a reference into a cluster if its Jaccard similarity to "
            "the cluster's combined reads is >= this value. Default: 0.8."
        ),
    )
    parser.add_argument(
        "--jaccard-drop-if-lte-threshold",
        type=_fraction,
        default=0.5,
        help=(
            "Stop scanning smaller references once even their best-possible "
            "Jaccard similarity (an upper bound from read counts alone) is "
            "<= this value. Default: 0.5."
        ),
    )
    parser.set_defaults(func=run_cluster)


def run_cluster(args: argparse.Namespace) -> None:
    started_at = datetime.now(UTC)
    if args.jaccard_drop_if_lte_threshold > args.jaccard_merge_if_gte_threshold:
        print(
            "error: --jaccard-drop-if-lte-threshold must be <= "
            "--jaccard-merge-if-gte-threshold",
            file=sys.stderr,
        )
        raise SystemExit(1)

    alignments_dir = args.working_dir / "alignments"
    if not alignments_dir.is_dir():
        print(
            f"error: no 'alignments' directory under {args.working_dir} "
            "(run 'whichref align' first)",
            file=sys.stderr,
        )
        raise SystemExit(1)

    aligner_names = sorted(path.stem for path in alignments_dir.glob("*.parquet"))
    if not aligner_names:
        print(
            f"error: no alignment results (*.parquet) found under {alignments_dir}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    clusters_dir = args.working_dir / "clusters"
    result = run_clustering(
        aligner_names=aligner_names,
        alignments_dir=alignments_dir,
        clusters_dir=clusters_dir,
        cluster_method=args.cluster_method,
        merge_threshold=args.jaccard_merge_if_gte_threshold,
        drop_threshold=args.jaccard_drop_if_lte_threshold,
    )

    for name, summary in result.items():
        print(
            f"{name}: {summary['references']} references -> "
            f"{summary['clusters']} clusters -> {summary['parquet_path']}"
        )
        for detail in summary["details"]:
            members = ", ".join(
                f"{member['reference']} ({member['read_count']} reads)"
                for member in detail["members"]
            )
            print(f"  cluster {detail['cluster_id']}: {members}")

    write_cluster_report(result, clusters_dir / "index.html")
    write_params_toml(
        command=["whichref", *sys.argv[1:]],
        parameters={
            key: value
            for key, value in vars(args).items()
            if key not in {"func", "command"}
        },
        started_at=started_at,
        finished_at=datetime.now(UTC),
        output_path=clusters_dir / "params.toml",
    )

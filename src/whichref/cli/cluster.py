from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from whichref.clustering import CLUSTER_METHODS, DEFAULT_CLUSTER_METHOD, run_clustering
from whichref.metadata import load_reference_metadata
from whichref.params import write_params_toml
from whichref.pipeline import OutputExistsError, check_safe_to_cluster
from whichref.report import write_cluster_report


def _existing_file(value: str) -> Path:
    path = Path(value)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"file not found: {path}")
    return path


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
        "--no-cluster-subtract",
        dest="cluster_subtract",
        action="store_false",
        default=True,
        help=(
            "Once a cluster is formed, its reads are by default subtracted "
            "from references not yet clustered, so reads already explained "
            "by an earlier cluster don't also count for a later one. Pass "
            "this flag to disable that and cluster on the raw read sets."
        ),
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress progress and summary output (errors are still shown).",
    )
    parser.add_argument(
        "--reference-metadata",
        type=_existing_file,
        help=(
            "TSV file: first column is the reference id (matching the "
            "FASTA/SAM name, i.e. up to the first space); remaining "
            "header-named columns are added as extra columns, right after "
            "the reference, in any cluster table that has a matching "
            "reference."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the 'clusters' directory's existing output.",
    )
    parser.add_argument(
        "--title",
        help="Title for the HTML report (index.html), in place of the "
        "default 'whichref: cluster'.",
    )
    parser.set_defaults(func=run_cluster)


def run_cluster(args: argparse.Namespace) -> None:
    started_at = datetime.now(UTC)
    alignments_dir = args.working_dir / "alignments"
    if not alignments_dir.is_dir():
        print(
            f"error: no 'alignments' directory under {args.working_dir} "
            "(run 'whichref align' first)",
            file=sys.stderr,
        )
        raise SystemExit(1)

    aligner_names = sorted(
        sub.name
        for sub in alignments_dir.iterdir()
        if sub.is_dir() and (sub / f"{sub.name}.parquet").is_file()
    )
    if not aligner_names:
        print(
            f"error: no merged alignment results found under {alignments_dir} "
            "(run 'whichref merge-align' first)",
            file=sys.stderr,
        )
        raise SystemExit(1)

    metadata: dict[str, dict[str, str]] = {}
    metadata_columns: list[str] = []
    metadata_is_numeric: dict[str, bool] = {}
    if args.reference_metadata is not None:
        metadata, metadata_columns, metadata_is_numeric = load_reference_metadata(
            args.reference_metadata
        )

    clusters_dir = args.working_dir / "clusters"
    try:
        check_safe_to_cluster(clusters_dir, force=args.force)
    except OutputExistsError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    result = run_clustering(
        aligner_names=aligner_names,
        alignments_dir=alignments_dir,
        clusters_dir=clusters_dir,
        cluster_method=args.cluster_method,
        merge_threshold=args.jaccard_merge_if_gte_threshold,
        subtract=args.cluster_subtract,
        quiet=args.quiet,
    )

    if not args.quiet:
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
            if summary["zero_after_subtraction"]:
                print(
                    f"  {len(summary['zero_after_subtraction'])} references "
                    "with zero reads after subtraction"
                )
            if summary["unmatched"]:
                print(
                    f"  {len(summary['unmatched'])} references with no "
                    "matching reads"
                )

    write_cluster_report(
        result,
        clusters_dir / "index.html",
        metadata=metadata,
        metadata_columns=metadata_columns,
        metadata_is_numeric=metadata_is_numeric,
        title=args.title,
    )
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

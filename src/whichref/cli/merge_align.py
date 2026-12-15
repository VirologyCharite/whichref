from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from whichref.aligners import ALIGNERS
from whichref.params import write_params_toml
from whichref.pipeline import (
    OutputExistsError,
    aligners_with_unit_outputs,
    check_samtools_available,
    merge_align,
)
from whichref.report import write_merge_align_report


def _parse_aligners(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = [name for name in names if name not in ALIGNERS]
    if unknown:
        valid = ", ".join(sorted(ALIGNERS))
        raise argparse.ArgumentTypeError(
            f"unknown aligner(s): {', '.join(unknown)} (choose from: {valid})"
        )
    return names


def add_merge_align_subcommand(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "merge-align",
        help="Merge each aligner's per-file alignments into one BAM+parquet.",
        description="Merge each aligner's per-file alignments into one BAM+parquet.",
    )
    parser.add_argument(
        "--working-dir",
        required=True,
        type=Path,
        help="Directory already containing an 'alignments' subdirectory "
        "written by 'whichref align'.",
    )
    parser.add_argument(
        "--aligners",
        type=_parse_aligners,
        default=None,
        help=(
            f"Comma-separated aligners to merge. Choices: "
            f"{', '.join(sorted(ALIGNERS))}. Default: every aligner with "
            "per-file alignments under 'alignments'."
        ),
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help=(
            "Threads for 'samtools merge'. >0 exact count, 0 all available "
            "cores, <0 all but that many cores. Default: 1."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an aligner's existing merged output.",
    )
    parser.set_defaults(func=run_merge_align)


def run_merge_align(args: argparse.Namespace) -> None:
    aligner_names = args.aligners
    if aligner_names is None:
        aligner_names = aligners_with_unit_outputs(args.working_dir)
        if not aligner_names:
            print(
                f"error: no per-file alignments found under "
                f"{args.working_dir / 'alignments'} (run 'whichref align' first)",
                file=sys.stderr,
            )
            raise SystemExit(1)

    if not check_samtools_available():
        print(
            "error: 'samtools' is required (for merging) but was not found "
            "on PATH.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    started_at = datetime.now(UTC)
    try:
        result = merge_align(
            aligner_names=aligner_names,
            working_dir=args.working_dir,
            threads=args.threads,
            force=args.force,
        )
    except (OutputExistsError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    for name, summary in result.items():
        print(
            f"{name}: {summary['rows']} rows, {summary['reads']} reads, "
            f"{summary['references_matched']}/{summary['references_total']} "
            f"references -> {summary['parquet_path']}"
        )

    alignments_dir = args.working_dir / "alignments"
    write_merge_align_report(result, alignments_dir / "index.html")
    write_params_toml(
        command=["whichref", *sys.argv[1:]],
        parameters={
            key: value
            for key, value in vars(args).items()
            if key not in {"func", "command"}
        },
        started_at=started_at,
        finished_at=datetime.now(UTC),
        output_path=alignments_dir / "merge-align-params.toml",
    )

from __future__ import annotations

import argparse
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path

from whichref.aligners import ALIGNERS, DEFAULT_ALIGNERS
from whichref.params import write_params_toml
from whichref.pipeline import (
    WorkingDirectoryNotEmptyError,
    check_aligners_available,
    plan_pipeline,
    prepare_working_dir,
    run_pipeline,
)
from whichref.report import write_align_report

DEFAULT_THRESHOLD = 0.9

_PER_ALIGNER_THRESHOLD_FLAGS = {"bwa-mem": "bwa_mem_threshold"}
_PER_ALIGNER_BUILD_ARGS_FLAGS = {
    "bowtie2": "bowtie2_build_args",
    "bwa-mem": "bwa_index_args",
}
_PER_ALIGNER_MATCH_ARGS_FLAGS = {
    "bowtie2": "bowtie2_match_args",
    "bwa-mem": "bwa_mem_match_args",
}


def _existing_file(value: str) -> Path:
    path = Path(value)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"file not found: {path}")
    return path


def _parse_aligners(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = [name for name in names if name not in ALIGNERS]
    if unknown:
        valid = ", ".join(sorted(ALIGNERS))
        raise argparse.ArgumentTypeError(
            f"unknown aligner(s): {', '.join(unknown)} (choose from: {valid})"
        )
    return names


def _parse_arg_string(value: str) -> list[str]:
    return shlex.split(value)


def _threshold(value: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a number: {value}") from error
    if not (0.1 < number <= 1.0):
        raise argparse.ArgumentTypeError(
            f"threshold must be in the range (0.1, 1.0]: {value}"
        )
    return number


def add_align_subcommand(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "align",
        help="Build indexes and align reads against reference sequences.",
        description="Build indexes and align reads against reference sequences.",
    )
    parser.add_argument(
        "--reference",
        required=True,
        type=_existing_file,
        help="FASTA file containing reference sequences.",
    )
    parser.add_argument(
        "--reads1",
        required=True,
        type=_existing_file,
        help="FASTQ file of reads (single-end, or R1 of a paired-end run).",
    )
    parser.add_argument(
        "--reads2",
        type=_existing_file,
        help="FASTQ file of R2 reads, for a paired-end run.",
    )
    parser.add_argument(
        "--working-dir",
        required=True,
        type=Path,
        help=(
            "Directory for indexes and alignment output. Created if missing; "
            "must be empty if it already exists."
        ),
    )
    parser.add_argument(
        "--aligners",
        type=_parse_aligners,
        default=DEFAULT_ALIGNERS,
        help=(
            f"Comma-separated aligners to run. Choices: "
            f"{', '.join(sorted(ALIGNERS))}. Default: "
            f"{','.join(DEFAULT_ALIGNERS)}."
        ),
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help=(
            "Threads per aligner. >0 exact count, 0 all available cores, "
            "<0 all but that many cores. Default: 1."
        ),
    )
    parser.add_argument(
        "--bwa-mem-threshold",
        type=_threshold,
        default=DEFAULT_THRESHOLD,
        help=(
            "Score-ratio in (0.1, 1.0] above which a reference tie is kept "
            f"for bwa-mem (its '-z'). Default: {DEFAULT_THRESHOLD}."
        ),
    )
    parser.add_argument(
        "--bowtie2-build-args",
        type=_parse_arg_string,
        help="Extra arguments passed to 'bowtie2-build'.",
    )
    parser.add_argument(
        "--bowtie2-match-args",
        type=_parse_arg_string,
        help="Arguments passed to 'bowtie2' for alignment, overriding the default.",
    )
    parser.add_argument(
        "--bwa-index-args",
        type=_parse_arg_string,
        help="Extra arguments passed to 'bwa index'.",
    )
    parser.add_argument(
        "--bwa-mem-match-args",
        type=_parse_arg_string,
        help="Arguments passed to 'bwa mem' for alignment, overriding the default.",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Print the commands that would be run, without running them.",
    )
    parser.set_defaults(func=run_align)


def run_align(args: argparse.Namespace) -> None:
    build_args_overrides: dict[str, list[str]] = {}
    match_args_overrides: dict[str, list[str]] = {}
    threshold_overrides: dict[str, float] = {}
    for name in args.aligners:
        build_flag = _PER_ALIGNER_BUILD_ARGS_FLAGS.get(name)
        if build_flag is not None and getattr(args, build_flag) is not None:
            build_args_overrides[name] = getattr(args, build_flag)
        match_flag = _PER_ALIGNER_MATCH_ARGS_FLAGS.get(name)
        if match_flag is not None and getattr(args, match_flag) is not None:
            match_args_overrides[name] = getattr(args, match_flag)
        threshold_flag = _PER_ALIGNER_THRESHOLD_FLAGS.get(name)
        if threshold_flag is not None and getattr(args, threshold_flag) is not None:
            threshold_overrides[name] = getattr(args, threshold_flag)

    if args.dry_run:
        plan = plan_pipeline(
            aligner_names=args.aligners,
            reference=args.reference,
            reads1=args.reads1,
            reads2=args.reads2,
            working_dir=args.working_dir,
            threads=args.threads,
            build_args_overrides=build_args_overrides,
            match_args_overrides=match_args_overrides,
            threshold_overrides=threshold_overrides,
        )
        for name, commands in plan.items():
            print(f"{name}:")
            print(f"  {shlex.join(commands['build_command'])}")
            print(f"  {shlex.join(commands['align_command'])}")
        return

    started_at = datetime.now(UTC)
    missing = check_aligners_available(args.aligners)
    if missing:
        for name, executables in missing.items():
            print(
                f"error: aligner '{name}' requires "
                f"{', '.join(executables)} on PATH, but it was not found.",
                file=sys.stderr,
            )
        raise SystemExit(1)

    try:
        prepare_working_dir(args.working_dir)
    except WorkingDirectoryNotEmptyError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    result = run_pipeline(
        aligner_names=args.aligners,
        reference=args.reference,
        reads1=args.reads1,
        reads2=args.reads2,
        working_dir=args.working_dir,
        threads=args.threads,
        build_args_overrides=build_args_overrides,
        match_args_overrides=match_args_overrides,
        threshold_overrides=threshold_overrides,
    )

    for name, summary in result.items():
        print(
            f"{name}: {summary['rows']} rows, {summary['reads']} reads, "
            f"{summary['references_matched']}/{summary['references_total']} "
            f"references -> {summary['parquet_path']}"
        )

    alignments_dir = args.working_dir / "alignments"
    write_align_report(result, alignments_dir / "index.html")
    write_params_toml(
        command=["whichref", *sys.argv[1:]],
        parameters={
            key: value
            for key, value in vars(args).items()
            if key not in {"func", "command"}
        },
        started_at=started_at,
        finished_at=datetime.now(UTC),
        output_path=alignments_dir / "params.toml",
    )

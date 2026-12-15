from __future__ import annotations

import argparse
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path

from whichref.aligners import ALIGNERS, DEFAULT_ALIGNERS
from whichref.aligners.base import ReadGroup
from whichref.params import write_params_toml
from whichref.pipeline import (
    DownstreamOutputsExistError,
    IndexNotBuiltError,
    InputCollisionError,
    OutputExistsError,
    ReadsUnit,
    align_units,
    check_aligners_available,
    check_samtools_available,
    plan_align,
    validate_align_request,
)

DEFAULT_THRESHOLD = 0.9


def _existing_file(value: str) -> Path:
    path = Path(value)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"file not found: {path}")
    return path


def _existing_file_list(value: str) -> list[Path]:
    return [_existing_file(item.strip()) for item in value.split(",") if item.strip()]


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


def _read_group(value: str) -> ReadGroup:
    tags: ReadGroup = []
    for entry in value.split(","):
        entry = entry.strip()
        if not entry:
            continue
        tag, sep, tag_value = entry.partition(":")
        tag = tag.strip()
        tag_value = tag_value.strip()
        if not sep or not tag or not tag_value:
            raise argparse.ArgumentTypeError(
                f"invalid --read-group entry (expected TAG:VALUE): {entry}"
            )
        tags.append((tag, tag_value))
    if not any(tag == "ID" for tag, _ in tags):
        raise argparse.ArgumentTypeError(
            "--read-group must include an ID:<value> entry"
        )
    return tags


def _build_units(
    reads1: list[Path], reads2: list[Path], reads: list[Path]
) -> list[ReadsUnit]:
    if bool(reads1) != bool(reads2):
        raise ValueError("--reads1 and --reads2 must both be given, or neither")
    if reads1 and len(reads1) != len(reads2):
        raise ValueError(
            f"--reads1 ({len(reads1)} file(s)) and --reads2 ({len(reads2)} "
            "file(s)) must list the same number of files, in corresponding order"
        )
    units = [ReadsUnit(r1, r2) for r1, r2 in zip(reads1, reads2)]
    units += [ReadsUnit(r) for r in reads]
    if not units:
        raise ValueError(
            "no input files given (use --reads1/--reads2 and/or --reads)"
        )
    return units


def add_align_subcommand(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "align",
        help="Align reads against an index already built by 'whichref index'.",
        description="Align reads against an index already built by 'whichref index'.",
    )
    parser.add_argument(
        "--working-dir",
        required=True,
        type=Path,
        help="Directory already containing an index built by 'whichref index'.",
    )
    parser.add_argument(
        "--reads1",
        type=_existing_file_list,
        action="extend",
        default=[],
        help="FASTQ file(s) of R1 reads, for paired-end runs. Comma-separated "
        "and/or repeatable. Must pair up, in order, with --reads2.",
    )
    parser.add_argument(
        "--reads2",
        type=_existing_file_list,
        action="extend",
        default=[],
        help="FASTQ file(s) of R2 reads, matching --reads1 in order and count.",
    )
    parser.add_argument(
        "--reads",
        type=_existing_file_list,
        action="extend",
        default=[],
        help="FASTQ file(s) of single-end reads. Comma-separated and/or "
        "repeatable.",
    )
    parser.add_argument(
        "--read-group",
        type=_read_group,
        help="Read group for every file given in this invocation, as "
        "comma-separated TAG:VALUE pairs, e.g. "
        "'ID:lane1,SM:sample1,LB:lib1,PL:ILLUMINA'. Must include ID.",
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
        "--bowtie2-match-args",
        type=_parse_arg_string,
        help="Arguments passed to 'bowtie2' for alignment, overriding the default.",
    )
    parser.add_argument(
        "--bwa-mem-match-args",
        type=_parse_arg_string,
        help="Arguments passed to 'bwa mem' for alignment, overriding the default.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite a per-file output that already exists.",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Print the commands that would be run, without running them.",
    )
    parser.set_defaults(func=run_align)


_PER_ALIGNER_THRESHOLD_FLAGS = {"bwa-mem": "bwa_mem_threshold"}
_PER_ALIGNER_MATCH_ARGS_FLAGS = {
    "bowtie2": "bowtie2_match_args",
    "bwa-mem": "bwa_mem_match_args",
}


def run_align(args: argparse.Namespace) -> None:
    try:
        units = _build_units(args.reads1, args.reads2, args.reads)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    match_args_overrides: dict[str, list[str]] = {}
    threshold_overrides: dict[str, float] = {}
    for name in args.aligners:
        match_flag = _PER_ALIGNER_MATCH_ARGS_FLAGS.get(name)
        if match_flag is not None and getattr(args, match_flag) is not None:
            match_args_overrides[name] = getattr(args, match_flag)
        threshold_flag = _PER_ALIGNER_THRESHOLD_FLAGS.get(name)
        if threshold_flag is not None and getattr(args, threshold_flag) is not None:
            threshold_overrides[name] = getattr(args, threshold_flag)

    if args.dry_run:
        plan = plan_align(
            aligner_names=args.aligners,
            units=units,
            working_dir=args.working_dir,
            threads=args.threads,
            match_args_overrides=match_args_overrides,
            threshold_overrides=threshold_overrides,
            read_group=args.read_group,
        )
        for name, unit_plans in plan.items():
            print(f"{name}:")
            for unit_plan in unit_plans:
                align_str = shlex.join(unit_plan["align_command"])
                sam_str = shlex.quote(str(unit_plan["sam_path"]))
                stderr_str = shlex.quote(str(unit_plan["stderr_path"]))
                filter_command = unit_plan["filter_command"]
                if filter_command is None:
                    print(f"  {align_str} > {sam_str} 2> {stderr_str}")
                else:
                    filter_str = shlex.join(filter_command)
                    print(f"  {align_str} 2> {stderr_str} | {filter_str} > {sam_str}")
                print(f"  {shlex.join(unit_plan['sort_command'])}")
                print(f"  rm {sam_str}")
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
    if not check_samtools_available():
        print(
            "error: 'samtools' is required (to sort alignments) but was not "
            "found on PATH.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    try:
        validate_align_request(args.aligners, units, args.working_dir, args.force)
    except (
        InputCollisionError,
        IndexNotBuiltError,
        DownstreamOutputsExistError,
        OutputExistsError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    result = align_units(
        aligner_names=args.aligners,
        units=units,
        working_dir=args.working_dir,
        threads=args.threads,
        match_args_overrides=match_args_overrides,
        threshold_overrides=threshold_overrides,
        read_group=args.read_group,
    )

    for name, summaries in result.items():
        for summary in summaries:
            print(
                f"{name}: {summary['basename']}: {summary['rows']} rows, "
                f"{summary['reads']} reads, "
                f"{summary['references_matched']}/{summary['references_total']} "
                f"references -> {summary['bam_path']}"
            )

    finished_at = datetime.now(UTC)
    params_dir = args.working_dir / "alignments" / "params"
    write_params_toml(
        command=["whichref", *sys.argv[1:]],
        parameters={
            key: value
            for key, value in vars(args).items()
            if key not in {"func", "command"}
        },
        started_at=started_at,
        finished_at=finished_at,
        output_path=params_dir / f"align-{started_at:%Y%m%dT%H%M%SZ}.toml",
    )

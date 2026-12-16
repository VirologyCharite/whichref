from __future__ import annotations

import argparse
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path

from whichref.aligners import ALIGNERS, DEFAULT_ALIGNERS
from whichref.params import write_params_toml
from whichref.pipeline import (
    DownstreamOutputsExistError,
    build_indexes,
    check_aligners_available,
    check_safe_to_index,
    plan_indexes,
)

_PER_ALIGNER_BUILD_ARGS_FLAGS = {
    "bowtie2": "bowtie2_build_args",
    "bwa-mem": "bwa_index_args",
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


def add_index_subcommand(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "index",
        help="Build aligner indexes for a reference, once, up front.",
        description="Build aligner indexes for a reference, once, up front.",
    )
    parser.add_argument(
        "--reference",
        required=True,
        type=_existing_file,
        help="FASTA file containing reference sequences.",
    )
    parser.add_argument(
        "--working-dir",
        required=True,
        type=Path,
        help="Directory for the index (and later, alignment/cluster output). "
        "Created if missing.",
    )
    parser.add_argument(
        "--aligners",
        type=_parse_aligners,
        default=DEFAULT_ALIGNERS,
        help=(
            f"Comma-separated aligners to build indexes for. Choices: "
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
        "--bowtie2-build-args",
        type=_parse_arg_string,
        help="Extra arguments passed to 'bowtie2-build'.",
    )
    parser.add_argument(
        "--bwa-index-args",
        type=_parse_arg_string,
        help="Extra arguments passed to 'bwa index'.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild even if 'alignments' and/or 'clusters' already has "
        "output built from this index.",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Print the commands that would be run, without running them.",
    )
    parser.set_defaults(func=run_index)


def run_index(args: argparse.Namespace) -> None:
    build_args_overrides: dict[str, list[str]] = {}
    for name in args.aligners:
        build_flag = _PER_ALIGNER_BUILD_ARGS_FLAGS.get(name)
        if build_flag is not None and getattr(args, build_flag) is not None:
            build_args_overrides[name] = getattr(args, build_flag)

    if args.dry_run:
        plan = plan_indexes(
            aligner_names=args.aligners,
            reference=args.reference,
            working_dir=args.working_dir,
            threads=args.threads,
            build_args_overrides=build_args_overrides,
        )
        for name, index_plan in plan.items():
            print(f"{name}:")
            command_str = shlex.join(index_plan["build_command"])
            stdout_str = shlex.quote(str(index_plan["stdout_path"]))
            stderr_str = shlex.quote(str(index_plan["stderr_path"]))
            print(f"  {command_str} > {stdout_str} 2> {stderr_str}")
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

    args.working_dir.mkdir(parents=True, exist_ok=True)
    try:
        check_safe_to_index(args.working_dir, force=args.force)
    except DownstreamOutputsExistError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    result = build_indexes(
        aligner_names=args.aligners,
        reference=args.reference,
        working_dir=args.working_dir,
        threads=args.threads,
        build_args_overrides=build_args_overrides,
    )

    for name, index_prefix in result.items():
        print(f"{name}: index built at {index_prefix}")

    write_params_toml(
        command=["whichref", *sys.argv[1:]],
        parameters={
            key: value
            for key, value in vars(args).items()
            if key not in {"func", "command"}
        },
        started_at=started_at,
        finished_at=datetime.now(UTC),
        output_path=args.working_dir / "index" / "params.toml",
    )

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from whichref.aligners import ALIGNERS
from whichref.sam import (
    count_header_references,
    rows_from_bowtie2_sam,
    rows_from_bwa_mem_sam,
    write_assignments_parquet,
)
from whichref.threads import resolve_thread_count

_SAM_PARSERS = {
    "bowtie2": rows_from_bowtie2_sam,
    "bwa-mem": rows_from_bwa_mem_sam,
}


class AlignerSummary(TypedDict):
    rows: int
    reads: int
    references_matched: int
    references_total: int
    sam_path: Path
    parquet_path: Path


AlignResult = dict[str, AlignerSummary]


class AlignerCommands(TypedDict):
    build_command: list[str]
    align_command: list[str]


PlanResult = dict[str, AlignerCommands]


class WorkingDirectoryNotEmptyError(RuntimeError):
    pass


def check_aligners_available(aligner_names: list[str]) -> dict[str, list[str]]:
    """Return, per requested aligner, any required executables not on PATH."""
    missing: dict[str, list[str]] = {}
    for name in aligner_names:
        aligner = ALIGNERS[name]()
        missing_executables = aligner.check_available()
        if missing_executables:
            missing[name] = missing_executables
    return missing


def prepare_working_dir(working_dir: Path) -> None:
    """Create working_dir, or require that it already be empty."""
    if working_dir.exists():
        if any(working_dir.iterdir()):
            raise WorkingDirectoryNotEmptyError(
                f"working directory already exists and is not empty: {working_dir}"
            )
    else:
        working_dir.mkdir(parents=True)


def plan_pipeline(
    aligner_names: list[str],
    reference: Path,
    reads1: Path,
    reads2: Path | None,
    working_dir: Path,
    threads: int,
    build_args_overrides: dict[str, list[str]],
    match_args_overrides: dict[str, list[str]],
    threshold_overrides: dict[str, float],
) -> PlanResult:
    """Return the commands run_pipeline would run, without running them."""
    resolved_threads = resolve_thread_count(threads)

    result: PlanResult = {}
    for name in aligner_names:
        aligner = ALIGNERS[name]()

        index_dir = working_dir / "index" / name
        build_args = build_args_overrides.get(name, aligner.default_build_args)
        build_command, index_prefix = aligner.build_index_command(
            reference, index_dir, build_args, resolved_threads
        )

        match_args = aligner.resolve_match_args(
            match_args_overrides.get(name), threshold_overrides.get(name)
        )
        align_command = aligner.align_command(
            index_prefix, reads1, reads2, match_args, resolved_threads
        )

        result[name] = {"build_command": build_command, "align_command": align_command}

    return result


def run_pipeline(
    aligner_names: list[str],
    reference: Path,
    reads1: Path,
    reads2: Path | None,
    working_dir: Path,
    threads: int,
    build_args_overrides: dict[str, list[str]],
    match_args_overrides: dict[str, list[str]],
    threshold_overrides: dict[str, float],
) -> AlignResult:
    resolved_threads = resolve_thread_count(threads)
    alignments_dir = working_dir / "alignments"
    alignments_dir.mkdir(parents=True, exist_ok=True)

    result: AlignResult = {}
    for name in aligner_names:
        aligner = ALIGNERS[name]()

        index_dir = working_dir / "index" / name
        index_dir.mkdir(parents=True, exist_ok=True)
        build_args = build_args_overrides.get(name, aligner.default_build_args)
        index_prefix = aligner.build_index(
            reference,
            index_dir,
            build_args,
            resolved_threads,
            index_dir / "build.stdout",
            index_dir / "build.stderr",
        )

        match_args = aligner.resolve_match_args(
            match_args_overrides.get(name), threshold_overrides.get(name)
        )

        sam_path = alignments_dir / f"{name}.sam"
        stderr_path = alignments_dir / f"{name}.stderr"
        aligner.align(
            index_prefix,
            reads1,
            reads2,
            sam_path,
            stderr_path,
            match_args,
            resolved_threads,
        )

        rows = _SAM_PARSERS[name](sam_path)
        parquet_path = alignments_dir / f"{name}.parquet"
        write_assignments_parquet(rows, parquet_path)

        total_references = count_header_references(sam_path)
        reads = {row.read_id for row in rows}
        references = {row.reference for row in rows}
        result[name] = {
            "rows": len(rows),
            "reads": len(reads),
            "references_matched": len(references),
            "references_total": total_references,
            "sam_path": sam_path,
            "parquet_path": parquet_path,
        }

    return result

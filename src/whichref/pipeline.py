from __future__ import annotations

from pathlib import Path

from whichref.aligners import ALIGNERS
from whichref.sam import (
    rows_from_bowtie2_sam,
    rows_from_bwa_mem_sam,
    write_assignments_parquet,
)
from whichref.threads import resolve_thread_count

_SAM_PARSERS = {
    "bowtie2": rows_from_bowtie2_sam,
    "bwa-mem": rows_from_bwa_mem_sam,
}


class OutputDirectoryNotEmptyError(RuntimeError):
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


def prepare_output_dir(output_dir: Path) -> None:
    """Create output_dir, or require that it already be empty."""
    if output_dir.exists():
        if any(output_dir.iterdir()):
            raise OutputDirectoryNotEmptyError(
                f"output directory already exists and is not empty: {output_dir}"
            )
    else:
        output_dir.mkdir(parents=True)


def run_pipeline(
    aligner_names: list[str],
    reference: Path,
    reads1: Path,
    reads2: Path | None,
    output_dir: Path,
    threads: int,
    threshold: float,
    build_args_overrides: dict[str, list[str]],
    match_args_overrides: dict[str, list[str]],
    threshold_overrides: dict[str, float],
) -> None:
    resolved_threads = resolve_thread_count(threads)
    alignments_dir = output_dir / "alignments"
    alignments_dir.mkdir(parents=True, exist_ok=True)

    for name in aligner_names:
        aligner = ALIGNERS[name]()

        index_dir = output_dir / "index" / name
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

        aligner_threshold = threshold_overrides.get(name, threshold)
        match_args = aligner.resolve_match_args(
            match_args_overrides.get(name), aligner_threshold
        )

        sam_path = alignments_dir / f"{name}.stdout"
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

        reads = {row.read_id for row in rows}
        references = {row.reference for row in rows}
        print(
            f"{name}: {len(rows)} rows, {len(reads)} reads, "
            f"{len(references)} references -> {parquet_path}"
        )

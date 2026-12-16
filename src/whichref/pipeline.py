from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import polars as pl

from whichref.aligners import ALIGNERS
from whichref.aligners.base import ReadGroup
from whichref.sam import (
    count_header_references,
    read_header_reference_names,
    rows_from_bowtie2_sam,
    rows_from_bwa_mem_sam,
    write_assignments_parquet,
)
from whichref.threads import resolve_thread_count

_SAM_PARSERS = {
    "bowtie2": rows_from_bowtie2_sam,
    "bwa-mem": rows_from_bwa_mem_sam,
}

_FASTQ_EXTENSIONS = (".fastq.gz", ".fq.gz", ".fastq", ".fq")


class DownstreamOutputsExistError(RuntimeError):
    """Output already exists downstream of a step that would invalidate it."""


class IndexNotBuiltError(RuntimeError):
    """An aligner's index has not been built yet under the working dir."""


class OutputExistsError(RuntimeError):
    """Output already exists and --force was not given to overwrite it."""


class InputCollisionError(RuntimeError):
    """Two inputs (or an input and a reserved name) share an output basename."""


@dataclass(frozen=True)
class ReadsUnit:
    """One file (single-end) or file pair (paired-end) to align."""

    reads1: Path
    reads2: Path | None = None


def unit_basename(unit: ReadsUnit) -> str:
    """The output basename for a unit: reads1's name, fastq extension stripped."""
    name = unit.reads1.name
    for ext in _FASTQ_EXTENSIONS:
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def check_basenames(units: list[ReadsUnit]) -> None:
    """Raise InputCollisionError on a duplicate or reserved output basename."""
    reserved = set(ALIGNERS)
    seen: dict[str, Path] = {}
    for unit in units:
        basename = unit_basename(unit)
        if basename in reserved:
            raise InputCollisionError(
                f"input basename '{basename}' (from {unit.reads1}) collides "
                "with a reserved aligner name"
            )
        if basename in seen:
            raise InputCollisionError(
                f"input basename '{basename}' is used by both "
                f"{seen[basename]} and {unit.reads1}"
            )
        seen[basename] = unit.reads1


def check_aligners_available(aligner_names: list[str]) -> dict[str, list[str]]:
    """Return, per requested aligner, any required executables not on PATH."""
    missing: dict[str, list[str]] = {}
    for name in aligner_names:
        aligner = ALIGNERS[name]()
        missing_executables = aligner.check_available()
        if missing_executables:
            missing[name] = missing_executables
    return missing


def check_samtools_available() -> bool:
    return shutil.which("samtools") is not None


def _has_outputs(directory: Path) -> bool:
    return directory.is_dir() and any(directory.iterdir())


def check_safe_to_cluster(clusters_dir: Path, force: bool = False) -> None:
    """Raise if clusters_dir already has output, unless force is set."""
    if force:
        return
    if _has_outputs(clusters_dir):
        raise OutputExistsError(
            f"'{clusters_dir}' already has cluster output (pass --force to overwrite)"
        )


def check_safe_to_index(working_dir: Path, force: bool = False) -> None:
    """Raise if 'alignments' or 'clusters' already has output under it."""
    if force:
        return
    alignments_dir = working_dir / "alignments"
    clusters_dir = working_dir / "clusters"
    if _has_outputs(alignments_dir) or _has_outputs(clusters_dir):
        raise DownstreamOutputsExistError(
            f"refusing to (re)build the index under {working_dir}: "
            "'alignments' and/or 'clusters' already has output built from it "
            "(pass --force to rebuild anyway)"
        )


class IndexPlan(TypedDict):
    build_command: list[str]
    stdout_path: Path
    stderr_path: Path


def plan_indexes(
    aligner_names: list[str],
    reference: Path,
    working_dir: Path,
    threads: int,
    build_args_overrides: dict[str, list[str]],
) -> dict[str, IndexPlan]:
    """Return the build command for each aligner, without running it."""
    resolved_threads = resolve_thread_count(threads)
    result: dict[str, IndexPlan] = {}
    for name in aligner_names:
        aligner = ALIGNERS[name]()
        index_dir = working_dir / "index" / name
        build_args = build_args_overrides.get(name, aligner.default_build_args)
        command, _ = aligner.build_index_command(
            reference, index_dir, build_args, resolved_threads
        )
        result[name] = {
            "build_command": command,
            "stdout_path": index_dir / "build.stdout",
            "stderr_path": index_dir / "build.stderr",
        }
    return result


def build_indexes(
    aligner_names: list[str],
    reference: Path,
    working_dir: Path,
    threads: int,
    build_args_overrides: dict[str, list[str]],
) -> dict[str, Path]:
    """Build an index for each aligner under working_dir/index/<name>."""
    resolved_threads = resolve_thread_count(threads)
    result: dict[str, Path] = {}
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
        result[name] = index_prefix
    return result


def check_index_built(aligner_names: list[str], working_dir: Path) -> list[str]:
    """Return the names among aligner_names whose index has not been built."""
    missing = []
    for name in aligner_names:
        aligner = ALIGNERS[name]()
        index_dir = working_dir / "index" / name
        if not aligner.index_built(index_dir):
            missing.append(name)
    return missing


def check_safe_to_align(aligner_names: list[str], working_dir: Path) -> list[str]:
    """Return aligners that already have merged or cluster output, for which
    adding more raw per-file alignments would silently invalidate it."""
    alignments_dir = working_dir / "alignments"
    clusters_dir = working_dir / "clusters"
    conflicts = []
    for name in aligner_names:
        merged_bam = alignments_dir / name / f"{name}.bam"
        merged_parquet = alignments_dir / name / f"{name}.parquet"
        cluster_parquet = clusters_dir / f"{name}.parquet"
        if merged_bam.exists() or merged_parquet.exists() or cluster_parquet.exists():
            conflicts.append(name)
    return conflicts


def existing_unit_outputs(
    aligner_names: list[str], units: list[ReadsUnit], working_dir: Path
) -> list[Path]:
    """Return per-file output paths that already exist for these units."""
    alignments_dir = working_dir / "alignments"
    existing: list[Path] = []
    for name in aligner_names:
        for unit in units:
            basename = unit_basename(unit)
            bam_path = alignments_dir / name / f"{basename}.bam"
            parquet_path = alignments_dir / name / f"{basename}.parquet"
            if bam_path.exists():
                existing.append(bam_path)
            elif parquet_path.exists():
                existing.append(parquet_path)
    return existing


def validate_align_request(
    aligner_names: list[str],
    units: list[ReadsUnit],
    working_dir: Path,
    force: bool,
) -> None:
    """Raise if this align request isn't safe to run; otherwise do nothing."""
    check_basenames(units)

    missing_index = check_index_built(aligner_names, working_dir)
    if missing_index:
        raise IndexNotBuiltError(
            "no index found for: "
            + ", ".join(missing_index)
            + " (run 'whichref index' first)"
        )

    conflicts = check_safe_to_align(aligner_names, working_dir)
    if conflicts:
        raise DownstreamOutputsExistError(
            "merged alignment or cluster output already exists for: "
            + ", ".join(conflicts)
            + " -- remove it, or run from 'whichref merge-align' onward, "
            "before adding more raw per-file alignments"
        )

    if not force:
        existing = existing_unit_outputs(aligner_names, units, working_dir)
        if existing:
            paths = ", ".join(str(path) for path in existing)
            raise OutputExistsError(
                f"output already exists: {paths} (pass --force to overwrite)"
            )


def unit_output_paths(output_dir: Path, basename: str) -> tuple[Path, Path, Path]:
    """Return (sam_path, stderr_path, bam_path) for a unit's per-file output."""
    sam_path = output_dir / f".{basename}.sam.tmp"
    stderr_path = output_dir / f"{basename}.stderr"
    bam_path = output_dir / f"{basename}.bam"
    return sam_path, stderr_path, bam_path


def sort_command(sam_path: Path, bam_path: Path, threads: int) -> list[str]:
    return [
        "samtools",
        "sort",
        "-@",
        str(max(threads - 1, 0)),
        "-O",
        "bam",
        "-o",
        str(bam_path),
        str(sam_path),
    ]


class UnitPlan(TypedDict):
    align_command: list[str]
    filter_command: list[str] | None
    sam_path: Path
    stderr_path: Path
    sort_command: list[str]
    bam_path: Path


def plan_align(
    aligner_names: list[str],
    units: list[ReadsUnit],
    working_dir: Path,
    threads: int,
    match_args_overrides: dict[str, list[str]],
    threshold_overrides: dict[str, float],
    read_group: ReadGroup | None,
) -> dict[str, list[UnitPlan]]:
    """Return the commands that would run for each aligner and unit."""
    resolved_threads = resolve_thread_count(threads)
    result: dict[str, list[UnitPlan]] = {}
    for name in aligner_names:
        aligner = ALIGNERS[name]()
        index_prefix = aligner.index_prefix(working_dir / "index" / name)
        match_args = aligner.resolve_match_args(
            match_args_overrides.get(name), threshold_overrides.get(name)
        )
        output_dir = working_dir / "alignments" / name
        plans: list[UnitPlan] = []
        for unit in units:
            basename = unit_basename(unit)
            sam_path, stderr_path, bam_path = unit_output_paths(output_dir, basename)
            align_command = aligner.align_command(
                index_prefix,
                unit.reads1,
                unit.reads2,
                match_args,
                resolved_threads,
                read_group,
            )
            plans.append(
                {
                    "align_command": align_command,
                    "filter_command": aligner.output_filter_command,
                    "sam_path": sam_path,
                    "stderr_path": stderr_path,
                    "sort_command": sort_command(sam_path, bam_path, resolved_threads),
                    "bam_path": bam_path,
                }
            )
        result[name] = plans
    return result


class UnitSummary(TypedDict):
    basename: str
    rows: int
    reads: int
    references_matched: int
    references_total: int
    bam_path: Path
    parquet_path: Path


AlignResult = dict[str, list[UnitSummary]]


def _sort_to_bam(sam_path: Path, bam_path: Path, threads: int) -> None:
    subprocess.run(sort_command(sam_path, bam_path, threads), check=True)


def align_units(
    aligner_names: list[str],
    units: list[ReadsUnit],
    working_dir: Path,
    threads: int,
    match_args_overrides: dict[str, list[str]],
    threshold_overrides: dict[str, float],
    read_group: ReadGroup | None,
) -> AlignResult:
    """Align every unit against each aligner's existing index.

    Each unit produces its own sorted BAM and parquet under
    working_dir/alignments/<aligner>/<basename>.{bam,parquet}.
    """
    resolved_threads = resolve_thread_count(threads)
    alignments_dir = working_dir / "alignments"

    result: AlignResult = {}
    for name in aligner_names:
        aligner = ALIGNERS[name]()
        index_prefix = aligner.index_prefix(working_dir / "index" / name)
        match_args = aligner.resolve_match_args(
            match_args_overrides.get(name), threshold_overrides.get(name)
        )
        output_dir = alignments_dir / name
        output_dir.mkdir(parents=True, exist_ok=True)

        summaries: list[UnitSummary] = []
        for unit in units:
            basename = unit_basename(unit)
            tmp_sam, stderr_path, bam_path = unit_output_paths(output_dir, basename)
            aligner.align(
                index_prefix,
                unit.reads1,
                unit.reads2,
                tmp_sam,
                stderr_path,
                match_args,
                resolved_threads,
                read_group,
            )

            rows = _SAM_PARSERS[name](tmp_sam)
            parquet_path = output_dir / f"{basename}.parquet"
            write_assignments_parquet(rows, parquet_path)
            total_references = count_header_references(tmp_sam)

            _sort_to_bam(tmp_sam, bam_path, resolved_threads)
            tmp_sam.unlink()

            reads = {row.read_id for row in rows}
            references = {row.reference for row in rows}
            summaries.append(
                {
                    "basename": basename,
                    "rows": len(rows),
                    "reads": len(reads),
                    "references_matched": len(references),
                    "references_total": total_references,
                    "bam_path": bam_path,
                    "parquet_path": parquet_path,
                }
            )
        result[name] = summaries
    return result


class AlignerSummary(TypedDict):
    rows: int
    reads: int
    references_matched: int
    references_total: int
    bam_path: Path
    parquet_path: Path


MergeResult = dict[str, AlignerSummary]


def aligners_with_unit_outputs(working_dir: Path) -> list[str]:
    """Aligners under 'alignments' that have at least one per-file BAM."""
    alignments_dir = working_dir / "alignments"
    if not alignments_dir.is_dir():
        return []
    names = []
    for sub in sorted(alignments_dir.iterdir()):
        if not sub.is_dir():
            continue
        if any(bam.name != f"{sub.name}.bam" for bam in sub.glob("*.bam")):
            names.append(sub.name)
    return names


def merge_align(
    aligner_names: list[str],
    working_dir: Path,
    threads: int,
    force: bool,
) -> MergeResult:
    """Merge each aligner's per-file BAMs/parquets into one BAM+parquet.

    Written to working_dir/alignments/<aligner>/<aligner>.{bam,bam.bai,parquet}.
    """
    resolved_threads = resolve_thread_count(threads)
    alignments_dir = working_dir / "alignments"
    clusters_dir = working_dir / "clusters"

    result: MergeResult = {}
    for name in aligner_names:
        output_dir = alignments_dir / name
        merged_bam = output_dir / f"{name}.bam"
        merged_parquet = output_dir / f"{name}.parquet"
        cluster_parquet = clusters_dir / f"{name}.parquet"

        unit_bams = (
            sorted(p for p in output_dir.glob("*.bam") if p.name != f"{name}.bam")
            if output_dir.is_dir()
            else []
        )
        if not unit_bams:
            raise RuntimeError(
                f"no per-file alignments found under {output_dir} "
                "(run 'whichref align' first)"
            )

        if not force and (
            merged_bam.exists() or merged_parquet.exists() or cluster_parquet.exists()
        ):
            raise OutputExistsError(
                f"'{name}' already has merged output under {output_dir} "
                "(or clustering already ran from it); pass --force to overwrite"
            )

        unit_parquets = sorted(
            p for p in output_dir.glob("*.parquet") if p.name != f"{name}.parquet"
        )

        subprocess.run(
            [
                "samtools",
                "merge",
                "-f",
                "-@",
                str(max(resolved_threads - 1, 0)),
                str(merged_bam),
                *(str(bam) for bam in unit_bams),
            ],
            check=True,
        )
        subprocess.run(["samtools", "index", str(merged_bam)], check=True)

        frame = pl.concat([pl.read_parquet(path) for path in unit_parquets])
        frame.write_parquet(merged_parquet)

        result[name] = {
            "rows": frame.height,
            "reads": frame["read_id"].n_unique(),
            "references_matched": frame["reference"].n_unique(),
            "references_total": len(read_header_reference_names(merged_bam)),
            "bam_path": merged_bam,
            "parquet_path": merged_parquet,
        }
    return result

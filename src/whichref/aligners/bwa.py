from __future__ import annotations

from pathlib import Path

from whichref.aligners.base import Aligner


class BwaMemAligner(Aligner):
    name = "bwa-mem"

    @property
    def required_executables(self) -> list[str]:
        return ["bwa"]

    @property
    def default_build_args(self) -> list[str]:
        return []

    @property
    def default_match_args(self) -> list[str]:
        return ["-h", "1000", "-u"]

    def resolve_match_args(
        self, override: list[str] | None, threshold: float
    ) -> list[str]:
        args = super().resolve_match_args(override, threshold)
        return [*args, "-z", str(threshold)]

    def build_index(
        self,
        reference_fasta: Path,
        index_dir: Path,
        build_args: list[str],
        threads: int,
        stdout_path: Path,
        stderr_path: Path,
    ) -> Path:
        index_prefix = index_dir / "index"
        self._run(
            [
                "bwa",
                "index",
                *build_args,
                "-p",
                str(index_prefix),
                str(reference_fasta),
            ],
            stdout_path,
            stderr_path,
        )
        return index_prefix

    def align(
        self,
        index_prefix: Path,
        reads1: Path,
        reads2: Path | None,
        sam_path: Path,
        stderr_path: Path,
        match_args: list[str],
        threads: int,
    ) -> Path:
        args = [
            "bwa",
            "mem",
            "-t",
            str(threads),
            *match_args,
            str(index_prefix),
            str(reads1),
        ]
        if reads2 is not None:
            args.append(str(reads2))
        self._run(args, sam_path, stderr_path)
        return sam_path


class _UnimplementedBwaAligner(Aligner):
    """Placeholder until we decide how to invoke this bwa variant."""

    @property
    def default_build_args(self) -> list[str]:
        return []

    @property
    def default_match_args(self) -> list[str]:
        return []

    def build_index(
        self,
        reference_fasta: Path,
        index_dir: Path,
        build_args: list[str],
        threads: int,
        stdout_path: Path,
        stderr_path: Path,
    ) -> Path:
        raise NotImplementedError(f"{self.name} is not implemented yet")

    def align(
        self,
        index_prefix: Path,
        reads1: Path,
        reads2: Path | None,
        sam_path: Path,
        stderr_path: Path,
        match_args: list[str],
        threads: int,
    ) -> Path:
        raise NotImplementedError(f"{self.name} is not implemented yet")


class BwaMem2Aligner(_UnimplementedBwaAligner):
    name = "bwa-mem2"

    @property
    def required_executables(self) -> list[str]:
        return ["bwa-mem2"]


class BwaAlnAligner(_UnimplementedBwaAligner):
    name = "bwa-aln"

    @property
    def required_executables(self) -> list[str]:
        return ["bwa"]

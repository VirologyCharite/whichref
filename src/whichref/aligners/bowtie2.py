from __future__ import annotations

from pathlib import Path

from whichref.aligners.base import Aligner


class Bowtie2Aligner(Aligner):
    name = "bowtie2"

    @property
    def required_executables(self) -> list[str]:
        return ["bowtie2", "bowtie2-build"]

    @property
    def default_build_args(self) -> list[str]:
        return []

    @property
    def default_match_args(self) -> list[str]:
        return ["--local", "--no-unal", "--all"]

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
                "bowtie2-build",
                "--threads",
                str(threads),
                *build_args,
                str(reference_fasta),
                str(index_prefix),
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
        args = ["bowtie2", "-p", str(threads), *match_args, "-x", str(index_prefix)]
        if reads2 is not None:
            args += ["-1", str(reads1), "-2", str(reads2)]
        else:
            args += ["-U", str(reads1)]
        self._run(args, sam_path, stderr_path)
        return sam_path

from __future__ import annotations

from pathlib import Path

from whichref.aligners.base import Aligner, ReadGroup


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

    def build_index_command(
        self,
        reference_fasta: Path,
        index_dir: Path,
        build_args: list[str],
        threads: int,
    ) -> tuple[list[str], Path]:
        index_prefix = self.index_prefix(index_dir)
        return (
            [
                "bowtie2-build",
                "--threads",
                str(threads),
                *build_args,
                str(reference_fasta),
                str(index_prefix),
            ],
            index_prefix,
        )

    def align_command(
        self,
        index_prefix: Path,
        reads1: Path,
        reads2: Path | None,
        match_args: list[str],
        threads: int,
        read_group: ReadGroup | None,
    ) -> list[str]:
        args = [
            "bowtie2",
            "--threads",
            str(threads),
        ]
        if read_group:
            for tag, value in read_group:
                if tag == "ID":
                    args += ["--rg-id", value]
            for tag, value in read_group:
                if tag != "ID":
                    args += ["--rg", f"{tag}:{value}"]
        args += [*match_args, "-x", str(index_prefix)]
        if reads2 is not None:
            args += ["-1", str(reads1), "-2", str(reads2)]
        else:
            args += ["-U", str(reads1)]
        return args

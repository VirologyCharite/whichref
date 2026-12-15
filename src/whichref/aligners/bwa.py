from __future__ import annotations

from pathlib import Path

from whichref.aligners.base import Aligner, ReadGroup, format_read_group_tags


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
        self, override: list[str] | None, threshold: float | None
    ) -> list[str]:
        args = super().resolve_match_args(override, threshold)
        return [*args, "-z", str(threshold)]

    @property
    def output_filter_command(self) -> list[str] | None:
        # bwa mem has no flag of its own (unlike bowtie2's --no-unal) to
        # skip writing out unmapped reads, so drop them on the fly instead.
        return ["samtools", "view", "-h", "-F", "4"]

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
                "bwa",
                "index",
                *build_args,
                "-p",
                str(index_prefix),
                str(reference_fasta),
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
            "bwa",
            "mem",
            "-t",
            str(threads),
        ]
        if read_group:
            rg_tags = format_read_group_tags(read_group, separator="\\t")
            args += ["-R", f"@RG\\t{rg_tags}"]
        args += [*match_args, str(index_prefix), str(reads1)]
        if reads2 is not None:
            args.append(str(reads2))
        return args


class _UnimplementedBwaAligner(Aligner):
    """Placeholder until we decide how to invoke this bwa variant."""

    @property
    def default_build_args(self) -> list[str]:
        return []

    @property
    def default_match_args(self) -> list[str]:
        return []

    def build_index_command(
        self,
        reference_fasta: Path,
        index_dir: Path,
        build_args: list[str],
        threads: int,
    ) -> tuple[list[str], Path]:
        raise NotImplementedError(f"{self.name} is not implemented yet")

    def align_command(
        self,
        index_prefix: Path,
        reads1: Path,
        reads2: Path | None,
        match_args: list[str],
        threads: int,
        read_group: ReadGroup | None,
    ) -> list[str]:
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

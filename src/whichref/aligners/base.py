from __future__ import annotations

import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path

ReadGroup = list[tuple[str, str]]


def format_read_group_tags(read_group: ReadGroup, separator: str = "\t") -> str:
    """Join (TAG, VALUE) pairs with separator as the tail of an @RG line.

    bwa's -R requires the literal two-character escape "\\t" rather than a
    real tab byte (it rejects real tabs outright and unescapes "\\t" itself),
    so callers building a bwa -R value must pass separator="\\\\t".
    """
    return separator.join(f"{tag}:{value}" for tag, value in read_group)


class Aligner(ABC):
    """Common interface for running a sequence aligner."""

    name: str

    @property
    @abstractmethod
    def required_executables(self) -> list[str]:
        """Executable names that must be on PATH to use this aligner."""

    @property
    @abstractmethod
    def default_build_args(self) -> list[str]:
        """Default extra arguments for index building."""

    @property
    @abstractmethod
    def default_match_args(self) -> list[str]:
        """Default extra arguments for alignment."""

    def check_available(self) -> list[str]:
        """Return the required executables that are missing from PATH."""
        return [
            executable
            for executable in self.required_executables
            if shutil.which(executable) is None
        ]

    def resolve_match_args(
        self, override: list[str] | None, threshold: float | None
    ) -> list[str]:
        """Combine a user override (or the default) with any derived args."""
        return list(override) if override is not None else list(self.default_match_args)

    @property
    def output_filter_command(self) -> list[str] | None:
        """Optional command alignment output is piped through before saving.

        For an aligner with no flag of its own to drop unmapped reads
        (unlike bowtie2's --no-unal), this pipes its SAM output through a
        filter on the fly, so the unmapped records never hit disk.
        """
        return None

    def index_prefix(self, index_dir: Path) -> Path:
        """Return the index prefix build_index_command would produce under index_dir."""
        return index_dir / "index"

    def index_built(self, index_dir: Path) -> bool:
        """Return whether an index already exists under index_dir."""
        return index_dir.is_dir() and any(index_dir.iterdir())

    @abstractmethod
    def build_index_command(
        self,
        reference_fasta: Path,
        index_dir: Path,
        build_args: list[str],
        threads: int,
    ) -> tuple[list[str], Path]:
        """Return the index-build command and the index prefix it would produce."""

    @abstractmethod
    def align_command(
        self,
        index_prefix: Path,
        reads1: Path,
        reads2: Path | None,
        match_args: list[str],
        threads: int,
        read_group: ReadGroup | None,
    ) -> list[str]:
        """Return the command that would align reads against index_prefix."""

    def build_index(
        self,
        reference_fasta: Path,
        index_dir: Path,
        build_args: list[str],
        threads: int,
        stdout_path: Path,
        stderr_path: Path,
    ) -> Path:
        """Build an index under index_dir and return its prefix path."""
        command, index_prefix = self.build_index_command(
            reference_fasta, index_dir, build_args, threads
        )
        self._run(command, stdout_path, stderr_path)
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
        read_group: ReadGroup | None = None,
    ) -> Path:
        """Align reads against index_prefix, writing SAM output to sam_path."""
        command = self.align_command(
            index_prefix, reads1, reads2, match_args, threads, read_group
        )
        self._run(command, sam_path, stderr_path, self.output_filter_command)
        return sam_path

    @staticmethod
    def _run(
        args: list[str],
        stdout_path: Path,
        stderr_path: Path,
        filter_args: list[str] | None = None,
    ) -> None:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        with stdout_path.open("w") as stdout_file, stderr_path.open("w") as stderr_file:
            if filter_args is None:
                subprocess.run(args, check=True, stdout=stdout_file, stderr=stderr_file)
                return
            upstream = subprocess.Popen(
                args, stdout=subprocess.PIPE, stderr=stderr_file
            )
            assert upstream.stdout is not None
            try:
                subprocess.run(
                    filter_args, stdin=upstream.stdout, stdout=stdout_file, check=True
                )
            finally:
                upstream.stdout.close()
                upstream.wait()
        if upstream.returncode != 0:
            raise subprocess.CalledProcessError(upstream.returncode, args)

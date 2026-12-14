from __future__ import annotations

import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path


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
    ) -> Path:
        """Align reads against index_prefix, writing SAM output to sam_path."""
        command = self.align_command(index_prefix, reads1, reads2, match_args, threads)
        self._run(command, sam_path, stderr_path)
        return sam_path

    @staticmethod
    def _run(args: list[str], stdout_path: Path, stderr_path: Path) -> None:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        with stdout_path.open("w") as stdout_file, stderr_path.open("w") as stderr_file:
            subprocess.run(args, check=True, stdout=stdout_file, stderr=stderr_file)

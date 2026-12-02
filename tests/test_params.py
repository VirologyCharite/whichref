from __future__ import annotations

import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path

from whichref.params import write_params_toml


def test_write_params_toml_records_command_and_parameters(tmp_path: Path) -> None:
    output_path = tmp_path / "alignments" / "params.toml"
    started_at = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    finished_at = started_at + timedelta(seconds=5)
    write_params_toml(
        command=["whichref", "align", "--reference", "ref.fasta"],
        parameters={
            "reference": tmp_path / "ref.fasta",
            "threads": 1,
            "threshold": 0.9,
            "aligners": ["bowtie2", "bwa-mem"],
        },
        started_at=started_at,
        finished_at=finished_at,
        output_path=output_path,
    )

    with output_path.open("rb") as handle:
        document = tomllib.load(handle)

    assert document["command"] == "whichref align --reference ref.fasta"
    assert document["parameters"] == {
        "reference": str(tmp_path / "ref.fasta"),
        "threads": 1,
        "threshold": 0.9,
        "aligners": ["bowtie2", "bwa-mem"],
    }
    assert document["timing"] == {
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_seconds": 5.0,
    }


def test_write_params_toml_drops_none_values(tmp_path: Path) -> None:
    output_path = tmp_path / "params.toml"
    now = datetime.now(UTC)
    write_params_toml(
        command=["whichref", "cluster"],
        parameters={"reads2": None, "bwa_mem_threshold": None, "threads": 4},
        started_at=now,
        finished_at=now,
        output_path=output_path,
    )

    with output_path.open("rb") as handle:
        document = tomllib.load(handle)

    assert document["parameters"] == {"threads": 4}


def test_write_params_toml_creates_parent_dir(tmp_path: Path) -> None:
    output_path = tmp_path / "nested" / "params.toml"
    now = datetime.now(UTC)
    write_params_toml(
        command=["whichref"],
        parameters={},
        started_at=now,
        finished_at=now,
        output_path=output_path,
    )
    assert output_path.is_file()

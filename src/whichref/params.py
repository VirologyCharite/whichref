from __future__ import annotations

import shlex
from datetime import datetime
from pathlib import Path
from typing import Any

import tomli_w


def _to_toml_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_to_toml_value(item) for item in value]
    return value


def write_params_toml(
    command: list[str],
    parameters: dict[str, Any],
    started_at: datetime,
    finished_at: datetime,
    output_path: Path,
) -> None:
    """Record the command, parameters, and timing a step was run with."""
    cleaned = {
        key: _to_toml_value(value)
        for key, value in parameters.items()
        if value is not None
    }
    document = {
        "command": shlex.join(command),
        "parameters": cleaned,
        "timing": {
            "started_at": started_at,
            "finished_at": finished_at,
            "elapsed_seconds": (finished_at - started_at).total_seconds(),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        tomli_w.dump(document, handle)

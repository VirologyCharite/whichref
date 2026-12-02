from __future__ import annotations

from pathlib import Path

import numpy as np

from whichref.plots import jaccard_matrix, write_jaccard_heatmap


def test_jaccard_matrix() -> None:
    read_sets = {
        "refA": frozenset({"r1", "r2", "r3"}),
        "refB": frozenset({"r1", "r2", "r4"}),
        "refC": frozenset({"r5"}),
    }
    matrix = jaccard_matrix(["refA", "refB", "refC"], read_sets)

    expected = np.array(
        [
            [1.0, 0.5, 0.0],
            [0.5, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    np.testing.assert_allclose(matrix, expected)


def test_jaccard_matrix_is_symmetric() -> None:
    read_sets = {
        "refA": frozenset(range(10)),
        "refB": frozenset(range(5, 15)),
        "refC": frozenset(range(20, 25)),
    }
    members = ["refA", "refB", "refC"]
    matrix = jaccard_matrix(members, read_sets)
    np.testing.assert_allclose(matrix, matrix.T)
    assert np.all(np.diag(matrix) == 1.0)


def test_write_jaccard_heatmap_creates_file(tmp_path: Path) -> None:
    read_sets = {
        "refA": frozenset({"r1", "r2", "r3"}),
        "refB": frozenset({"r1", "r2", "r4"}),
    }
    output_path = tmp_path / "plots" / "heatmap.png"
    write_jaccard_heatmap(["refA", "refB"], read_sets, output_path)
    assert output_path.is_file()
    assert output_path.stat().st_size > 0

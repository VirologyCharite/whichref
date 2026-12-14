from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from whichref.plots import (
    _dot_plot_points,
    compute_depth_array,
    coverage_statistics,
    jaccard_matrix,
    write_coverage_dot_plot,
    write_coverage_thumbnail,
    write_jaccard_heatmap,
)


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


def test_compute_depth_array() -> None:
    # Two reads spanning 1-5, one spanning 3-7, on a 10bp reference.
    depth = compute_depth_array([(1, 5), (1, 5), (3, 7)], length=10)
    expected = np.array([2, 2, 3, 3, 3, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(depth, expected)


def test_compute_depth_array_clamps_out_of_range_spans() -> None:
    # (0, 3) clamps to positions 1-3; (8, 20) starts past the reference
    # entirely (clamped start > clamped end) and is dropped.
    depth = compute_depth_array([(0, 3), (8, 20)], length=5)
    expected = np.array([1, 1, 1, 0, 0])
    np.testing.assert_array_equal(depth, expected)


def test_coverage_statistics() -> None:
    depth = np.array([0, 0, 2, 2, 2])
    stats = coverage_statistics(depth)
    assert stats.breadth_pct == pytest.approx(60.0)  # 3 of 5 positions covered
    assert stats.minimum == 0
    assert stats.maximum == 2
    assert stats.mean == pytest.approx(1.2)
    assert stats.median == pytest.approx(2.0)
    assert stats.sd == pytest.approx(np.std(depth))


def test_coverage_statistics_breadth_fully_and_never_covered() -> None:
    assert coverage_statistics(np.array([1, 2, 3])).breadth_pct == pytest.approx(100.0)
    assert coverage_statistics(np.array([0, 0, 0])).breadth_pct == pytest.approx(0.0)


def test_dot_plot_points_stacks_by_position() -> None:
    rows = [
        ("r1", 1, 2, True),
        ("r2", 2, 3, False),
    ]
    xs, ys, survived_flags, read_ids = _dot_plot_points(rows)
    points = sorted(zip(xs, ys, survived_flags, read_ids))
    assert points == [
        (1, 0, True, "r1"),
        (2, 0, True, "r1"),
        (2, 1, False, "r2"),
        (3, 0, False, "r2"),
    ]
    # Position 2 is covered by both reads -> two distinct y levels there.
    position_two_ys = {y for x, y in zip(xs, ys) if x == 2}
    assert position_two_ys == {0, 1}


def test_dot_plot_points_puts_surviving_reads_at_the_bottom() -> None:
    # The subtracted (red) read is listed first, but surviving (blue)
    # reads must still end up at the lower y level at every position.
    rows = [
        ("subtracted", 1, 3, False),
        ("surviving", 1, 3, True),
    ]
    xs, ys, survived_flags, read_ids = _dot_plot_points(rows)
    by_position: dict[int, dict[str, int]] = {}
    for x, y, read_id in zip(xs, ys, read_ids):
        by_position.setdefault(x, {})[read_id] = y
    for position in (1, 2, 3):
        assert by_position[position]["surviving"] < by_position[position]["subtracted"]


def test_write_coverage_dot_plot_creates_file(tmp_path: Path) -> None:
    rows = [("r1", 1, 10, True), ("r2", 5, 15, False)]
    output_path = tmp_path / "coverage" / "refA.html"
    write_coverage_dot_plot("refA", rows, output_path)
    assert output_path.is_file()
    html = output_path.read_text()
    assert "Read coverage: refA" in html
    # Both colors are present in the data, so both legend traces should
    # show up in the plot.
    assert "Surviving reads" in html
    assert "Subtracted reads" in html


def test_write_coverage_dot_plot_omits_absent_trace(tmp_path: Path) -> None:
    rows = [("r1", 1, 10, True)]
    output_path = tmp_path / "coverage" / "refA.html"
    write_coverage_dot_plot("refA", rows, output_path)
    html = output_path.read_text()
    assert "Surviving reads" in html
    assert "Subtracted reads" not in html


def test_write_coverage_thumbnail_creates_file(tmp_path: Path) -> None:
    rows = [("r1", 1, 10, True), ("r2", 5, 15, False)]
    output_path = tmp_path / "coverage" / "refA.png"
    write_coverage_thumbnail(rows, output_path)
    assert output_path.is_file()
    assert output_path.stat().st_size > 0

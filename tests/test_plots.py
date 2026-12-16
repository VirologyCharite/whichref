from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from whichref.plots import (
    MAX_INDIVIDUAL_READS_FOR_DOT_PLOT,
    _assign_pileup_rows,
    _draw_jaccard_panel,
    _pileup_line_segments,
    compute_depth_array,
    coverage_statistics,
    jaccard_counts,
    jaccard_matrix,
    write_coverage_dot_plot,
    write_coverage_thumbnail,
    write_jaccard_heatmap,
    write_jaccard_heatmap_pair,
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


def test_jaccard_counts() -> None:
    read_sets = {
        "refA": frozenset({"r1", "r2", "r3"}),
        "refB": frozenset({"r1", "r2", "r4"}),
        "refC": frozenset({"r5"}),
    }
    counts = jaccard_counts(["refA", "refB", "refC"], read_sets)

    # refA/refB: intersection {r1, r2} = 2, union {r1,r2,r3,r4} = 4.
    assert counts[0][1] == (2, 4)
    assert counts[1][0] == (2, 4)
    # refA/refC: no overlap.
    assert counts[0][2] == (0, 4)
    # Diagonal: a reference against itself is its own size over itself.
    assert counts[0][0] == (3, 3)
    assert counts[2][2] == (1, 1)


def test_jaccard_counts_matches_jaccard_matrix() -> None:
    read_sets = {
        "refA": frozenset(range(10)),
        "refB": frozenset(range(5, 15)),
        "refC": frozenset(range(20, 25)),
    }
    members = ["refA", "refB", "refC"]
    matrix = jaccard_matrix(members, read_sets)
    counts = jaccard_counts(members, read_sets)
    for i in range(len(members)):
        for j in range(len(members)):
            intersection_size, union_size = counts[i][j]
            expected = intersection_size / union_size if union_size else 0.0
            assert matrix[i, j] == pytest.approx(expected)


def test_jaccard_panel_formats_fraction_with_commas() -> None:
    read_sets = {
        "refA": frozenset(range(123456)),
        "refB": frozenset(range(60000, 183456)),
    }
    fig, ax = plt.subplots()
    try:
        _draw_jaccard_panel(
            ax, ["refA", "refB"], read_sets, title="", show_colorbar=True
        )
        texts = {t.get_text() for t in ax.texts}
    finally:
        plt.close(fig)
    assert "123,456/123,456" in texts
    assert "63,456/183,456" in texts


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


def test_write_jaccard_heatmap_pair_creates_file(tmp_path: Path) -> None:
    original_read_sets = {
        "refA": frozenset({"r1", "r2", "r3", "r9"}),
        "refB": frozenset({"r1", "r2", "r4", "r9"}),
    }
    read_sets = {
        "refA": frozenset({"r1", "r2", "r3"}),
        "refB": frozenset({"r1", "r2", "r4"}),
    }
    output_path = tmp_path / "plots" / "heatmap_pair.png"
    write_jaccard_heatmap_pair(
        ["refA", "refB"], original_read_sets, read_sets, output_path
    )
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


def test_assign_pileup_rows_reuses_finished_row() -> None:
    # (1, 3) and (4, 6) don't overlap, so the second should reuse row 0
    # rather than being given its own row.
    row_of, row_count = _assign_pileup_rows([(1, 3), (4, 6)])
    assert row_of == [0, 0]
    assert row_count == 1


def test_assign_pileup_rows_gives_overlapping_spans_different_rows() -> None:
    row_of, row_count = _assign_pileup_rows([(1, 5), (2, 6), (3, 7)])
    assert row_count == 3
    assert len(set(row_of)) == 3


def test_pileup_line_segments_one_segment_per_read() -> None:
    pileup = _pileup_line_segments([("r1", 1, 3), ("r2", 4, 6)])
    # Both reads fit on one row and each segment ends in a None separator.
    assert pileup.row_count == 1
    assert pileup.xs == [1, 3, None, 4, 6, None]
    assert pileup.ys == [0, 0, None, 0, 0, None]
    assert pileup.texts == ["r1", "r1", "", "r2", "r2", ""]


def test_pileup_line_segments_row_offset() -> None:
    pileup = _pileup_line_segments([("r1", 1, 3)], row_offset=5)
    assert pileup.ys == [5, 5, None]


def test_write_coverage_dot_plot_creates_file(tmp_path: Path) -> None:
    rows = [("r1", 1, 10, True), ("r2", 5, 15, False)]
    output_path = tmp_path / "coverage" / "refA.html"
    write_coverage_dot_plot("refA", rows, 20, output_path)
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
    write_coverage_dot_plot("refA", rows, 20, output_path)
    html = output_path.read_text()
    assert "Surviving reads" in html
    assert "Subtracted reads" not in html


def test_write_coverage_dot_plot_falls_back_to_histogram_past_cap(
    tmp_path: Path,
) -> None:
    rows = [
        (f"r{i}", 1, 5, i % 2 == 0)
        for i in range(MAX_INDIVIDUAL_READS_FOR_DOT_PLOT + 1)
    ]
    output_path = tmp_path / "coverage" / "refA.html"
    write_coverage_dot_plot("refA", rows, 10, output_path)
    html = output_path.read_text()
    # The histogram fallback says how many reads it's summarizing and
    # renders bars, not per-read lines.
    assert f"{len(rows):,} reads" in html
    assert "showing counts, not per-read identity" in html


def test_write_coverage_dot_plot_stays_under_cap_uses_lines(tmp_path: Path) -> None:
    rows = [
        (f"r{i}", 1, 5, True) for i in range(MAX_INDIVIDUAL_READS_FOR_DOT_PLOT)
    ]
    output_path = tmp_path / "coverage" / "refA.html"
    write_coverage_dot_plot("refA", rows, 10, output_path)
    html = output_path.read_text()
    assert "showing counts" not in html


def test_write_coverage_thumbnail_creates_file(tmp_path: Path) -> None:
    rows = [("r1", 1, 10, True), ("r2", 5, 15, False)]
    output_path = tmp_path / "coverage" / "refA.png"
    write_coverage_thumbnail(rows, 20, output_path)
    assert output_path.is_file()


def test_write_coverage_thumbnail_falls_back_to_histogram_past_cap(
    tmp_path: Path,
) -> None:
    rows = [
        (f"r{i}", 1, 5, True) for i in range(MAX_INDIVIDUAL_READS_FOR_DOT_PLOT + 1)
    ]
    output_path = tmp_path / "coverage" / "refA.png"
    write_coverage_thumbnail(rows, 10, output_path)
    assert output_path.is_file()
    assert output_path.stat().st_size > 0
    assert output_path.stat().st_size > 0

from __future__ import annotations

import heapq
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import seaborn as sns

# (read_id, ref_start, ref_end, survived_subtraction)
CoverageRow = tuple[str, int, int, bool]

# Past this many reads, an individual line per read is dropped in favor of
# a stacked read-count histogram (see write_coverage_dot_plot).
MAX_INDIVIDUAL_READS_FOR_DOT_PLOT = 5000


def jaccard_counts(
    members: list[str], read_sets: dict[str, frozenset[str]]
) -> list[list[tuple[int, int]]]:
    """Pairwise (intersection, union) read-set sizes behind each similarity."""
    size = len(members)
    counts = [[(0, 0)] * size for _ in range(size)]
    for i, ref_i in enumerate(members):
        reads_i = read_sets[ref_i]
        counts[i][i] = (len(reads_i), len(reads_i))
        for j in range(i + 1, size):
            reads_j = read_sets[members[j]]
            intersection_size = len(reads_i & reads_j)
            union_size = len(reads_i | reads_j)
            counts[i][j] = (intersection_size, union_size)
            counts[j][i] = (intersection_size, union_size)
    return counts


def jaccard_matrix(
    members: list[str], read_sets: dict[str, frozenset[str]]
) -> np.ndarray:
    """Pairwise Jaccard similarity of read sets among the given references."""
    counts = jaccard_counts(members, read_sets)
    size = len(members)
    matrix = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            intersection_size, union_size = counts[i][j]
            matrix[i, j] = intersection_size / union_size if union_size else 0.0
    return matrix


def _draw_jaccard_panel(
    ax: plt.Axes,
    members: list[str],
    read_sets: dict[str, frozenset[str]],
    title: str,
    show_colorbar: bool,
) -> None:
    """Draw one annotated Jaccard-similarity heatmap onto ax.

    Each cell shows its similarity and, underneath it in smaller text,
    the intersection/union read-count fraction behind it.
    """
    matrix = jaccard_matrix(members, read_sets)
    counts = jaccard_counts(members, read_sets)
    sns.heatmap(
        matrix,
        xticklabels=members,
        yticklabels=members,
        annot=False,
        cmap="viridis",
        vmin=0,
        vmax=1,
        square=True,
        cbar=show_colorbar,
        cbar_kws={"label": "Jaccard similarity"},
        ax=ax,
    )
    for i in range(len(members)):
        for j in range(len(members)):
            intersection_size, union_size = counts[i][j]
            ax.text(
                j + 0.5,
                i + 0.38,
                f"{matrix[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=10,
            )
            ax.text(
                j + 0.5,
                i + 0.68,
                f"{intersection_size:,}/{union_size:,}",
                ha="center",
                va="center",
                fontsize=7,
            )
    ax.set_title(title)


def write_jaccard_heatmap(
    members: list[str],
    read_sets: dict[str, frozenset[str]],
    output_path: Path,
) -> None:
    """Save a single annotated Jaccard-similarity heatmap."""
    width = max(4.5, len(members) * 0.7 + 1.0)
    height = max(4.0, len(members) * 0.7)
    fig, ax = plt.subplots(figsize=(width, height))
    _draw_jaccard_panel(ax, members, read_sets, title="", show_colorbar=True)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def write_jaccard_heatmap_pair(
    members: list[str],
    original_read_sets: dict[str, frozenset[str]],
    read_sets: dict[str, frozenset[str]],
    output_path: Path,
) -> None:
    """Save a pair of Jaccard-similarity heatmaps side by side: original
    read sets on the left, current (post-subtraction) read sets on the
    right, both over the same members in the same order."""
    panel_width = max(4.5, len(members) * 0.7 + 1.0)
    height = max(4.0, len(members) * 0.7)
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(panel_width * 2, height))
    _draw_jaccard_panel(
        ax_left, members, original_read_sets, "Original reads", show_colorbar=False
    )
    _draw_jaccard_panel(
        ax_right, members, read_sets, "After subtraction", show_colorbar=True
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def compute_depth_array(spans: list[tuple[int, int]], length: int) -> np.ndarray:
    """Per-base read depth (1..length) from a list of (start, end) spans."""
    diff = np.zeros(length + 2, dtype=np.int64)
    for start, end in spans:
        lo = max(1, start)
        hi = min(length, end)
        if lo > hi:
            continue
        diff[lo] += 1
        diff[hi + 1] -= 1
    return np.cumsum(diff)[1 : length + 1]


@dataclass(frozen=True)
class CoverageStats:
    breadth_pct: float
    minimum: int
    maximum: int
    mean: float
    median: float
    sd: float


def coverage_statistics(depth: np.ndarray) -> CoverageStats:
    length = len(depth)
    covered = int(np.count_nonzero(depth))
    return CoverageStats(
        breadth_pct=covered / length * 100 if length else 0.0,
        minimum=int(depth.min()),
        maximum=int(depth.max()),
        mean=float(depth.mean()),
        median=float(np.median(depth)),
        sd=float(depth.std()),
    )


def _assign_pileup_rows(spans: list[tuple[int, int]]) -> tuple[list[int], int]:
    """Greedily stack (start, end) spans into the fewest overlap-free rows.

    The same "assign a track" step genome browsers use for a pileup view.
    A min-heap of (row's current end, row) lets a row that has finished be
    reused by a later, non-overlapping span, in O(log n) per span, so the
    number of rows used is just the maximum simultaneous overlap.

    Returns each span's row, parallel to spans, and the total rows used.
    """
    order = sorted(range(len(spans)), key=lambda i: spans[i][0])
    free_rows: list[tuple[int, int]] = []
    row_of = [0] * len(spans)
    next_row = 0
    for i in order:
        start, end = spans[i]
        if free_rows and free_rows[0][0] < start:
            _, row = heapq.heappop(free_rows)
        else:
            row = next_row
            next_row += 1
        row_of[i] = row
        heapq.heappush(free_rows, (end, row))
    return row_of, next_row


@dataclass(frozen=True)
class PileupLines:
    xs: list[float | None]
    ys: list[float | None]
    texts: list[str]
    row_count: int


def _pileup_line_segments(
    rows: list[tuple[str, int, int]], row_offset: int = 0
) -> PileupLines:
    """One line segment per read (not one point per base it covers).

    Segments are None-separated so Plotly can draw them all as a single
    trace while still keeping each read's hover text distinct.
    """
    row_of, row_count = _assign_pileup_rows([(start, end) for _, start, end in rows])
    xs: list[float | None] = []
    ys: list[float | None] = []
    texts: list[str] = []
    for (read_id, start, end), row in zip(rows, row_of):
        y = row + row_offset
        xs += [start, end, None]
        ys += [y, y, None]
        texts += [read_id, read_id, ""]
    return PileupLines(xs, ys, texts, row_count)


SURVIVED_COLOR = "#1f77b4"
SUBTRACTED_COLOR = "#d62728"


def _coverage_histogram_depths(
    rows: list[CoverageRow], length: int
) -> tuple[np.ndarray, np.ndarray]:
    survived_spans = [(start, end) for _, start, end, survived in rows if survived]
    subtracted_spans = [
        (start, end) for _, start, end, survived in rows if not survived
    ]
    return (
        compute_depth_array(survived_spans, length),
        compute_depth_array(subtracted_spans, length),
    )


def _write_coverage_histogram_html(
    reference: str, rows: list[CoverageRow], length: int, output_path: Path
) -> None:
    """Fallback for very deep coverage: a stacked per-position read-count
    histogram. Its size is bounded by the reference length, not the read
    count, at the cost of per-read hover identity."""
    survived_depth, subtracted_depth = _coverage_histogram_depths(rows, length)
    positions = list(range(1, length + 1))

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=positions,
            y=survived_depth.tolist(),
            name="Surviving reads",
            marker_color=SURVIVED_COLOR,
        )
    )
    fig.add_trace(
        go.Bar(
            x=positions,
            y=subtracted_depth.tolist(),
            name="Subtracted reads",
            marker_color=SUBTRACTED_COLOR,
        )
    )
    fig.update_layout(
        title=f"Read coverage: {reference} "
        f"({len(rows):,} reads -- showing counts, not per-read identity)",
        xaxis_title="Position",
        yaxis_title="Read count",
        barmode="stack",
        bargap=0,
        template="plotly_white",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path, include_plotlyjs="cdn")


def _write_coverage_histogram_thumbnail(
    rows: list[CoverageRow], length: int, output_path: Path
) -> None:
    survived_depth, subtracted_depth = _coverage_histogram_depths(rows, length)
    positions = np.arange(1, length + 1)

    fig, ax = plt.subplots(figsize=(2.4, 1.0))
    ax.bar(positions, survived_depth, color=SURVIVED_COLOR, width=1.0, linewidth=0)
    ax.bar(
        positions,
        subtracted_depth,
        bottom=survived_depth,
        color=SUBTRACTED_COLOR,
        width=1.0,
        linewidth=0,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=100)
    plt.close(fig)


def write_coverage_dot_plot(
    reference: str, rows: list[CoverageRow], length: int, output_path: Path
) -> None:
    """Interactive per-read pileup coverage plot, as a Plotly HTML.

    One line segment per read, stacked like a genome-browser pileup, not
    one point per base it covers -- so cost scales with read count, not
    read count times read length. Past MAX_INDIVIDUAL_READS_FOR_DOT_PLOT
    reads, falls back to a stacked read-count histogram instead (see
    _write_coverage_histogram_html), which is bounded by reference length.
    """
    if len(rows) > MAX_INDIVIDUAL_READS_FOR_DOT_PLOT:
        _write_coverage_histogram_html(reference, rows, length, output_path)
        return

    survived_rows = [(rid, s, e) for rid, s, e, survived in rows if survived]
    subtracted_rows = [(rid, s, e) for rid, s, e, survived in rows if not survived]
    survived = _pileup_line_segments(survived_rows)
    subtracted = _pileup_line_segments(subtracted_rows, row_offset=survived.row_count)

    fig = go.Figure()
    for pileup, color, label in (
        (survived, SURVIVED_COLOR, "Surviving reads"),
        (subtracted, SUBTRACTED_COLOR, "Subtracted reads"),
    ):
        if not pileup.xs:
            continue
        fig.add_trace(
            go.Scattergl(
                x=pileup.xs,
                y=pileup.ys,
                mode="lines",
                line={"color": color, "width": 4},
                name=label,
                text=pileup.texts,
                hovertemplate="position %{x}<br>read %{text}<extra>"
                + label
                + "</extra>",
            )
        )
    fig.update_layout(
        title=f"Read coverage: {reference}",
        xaxis_title="Position",
        yaxis_title="Stacked reads",
        template="plotly_white",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path, include_plotlyjs="cdn")


def write_coverage_thumbnail(
    rows: list[CoverageRow], length: int, output_path: Path
) -> None:
    """Small static PNG preview of the same coverage pileup."""
    if len(rows) > MAX_INDIVIDUAL_READS_FOR_DOT_PLOT:
        _write_coverage_histogram_thumbnail(rows, length, output_path)
        return

    survived_spans = [(s, e) for _, s, e, survived in rows if survived]
    subtracted_spans = [(s, e) for _, s, e, survived in rows if not survived]
    survived_row_of, survived_row_count = _assign_pileup_rows(survived_spans)
    subtracted_row_of, _ = _assign_pileup_rows(subtracted_spans)

    fig, ax = plt.subplots(figsize=(2.4, 1.0))
    for (start, end), row in zip(survived_spans, survived_row_of):
        ax.plot([start, end], [row, row], color=SURVIVED_COLOR, linewidth=1.5)
    for (start, end), row in zip(subtracted_spans, subtracted_row_of):
        y = row + survived_row_count
        ax.plot([start, end], [y, y], color=SUBTRACTED_COLOR, linewidth=1.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=100)
    plt.close(fig)

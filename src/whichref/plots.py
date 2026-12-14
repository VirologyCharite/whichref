from __future__ import annotations

from collections import defaultdict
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


def jaccard_matrix(
    members: list[str], read_sets: dict[str, frozenset[str]]
) -> np.ndarray:
    """Pairwise Jaccard similarity of read sets among the given references."""
    size = len(members)
    matrix = np.zeros((size, size))
    for i, ref_i in enumerate(members):
        reads_i = read_sets[ref_i]
        matrix[i, i] = 1.0
        for j in range(i + 1, size):
            reads_j = read_sets[members[j]]
            union_size = len(reads_i | reads_j)
            value = len(reads_i & reads_j) / union_size if union_size else 0.0
            matrix[i, j] = value
            matrix[j, i] = value
    return matrix


def write_jaccard_heatmap(
    members: list[str],
    read_sets: dict[str, frozenset[str]],
    output_path: Path,
) -> None:
    """Save an annotated Jaccard-similarity heatmap for a set of references."""
    matrix = jaccard_matrix(members, read_sets)
    width = max(4.5, len(members) * 0.7 + 1.0)
    height = max(4.0, len(members) * 0.7)
    fig, ax = plt.subplots(figsize=(width, height))
    sns.heatmap(
        matrix,
        xticklabels=members,
        yticklabels=members,
        annot=True,
        fmt=".2f",
        cmap="viridis",
        vmin=0,
        vmax=1,
        square=True,
        cbar_kws={"label": "Jaccard similarity"},
        ax=ax,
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


def _dot_plot_points(
    rows: list[CoverageRow],
) -> tuple[list[int], list[int], list[bool], list[str]]:
    """Stack one point per (position, read) with no cross-position identity.

    For each position, reads covering it are assigned y = 0, 1, 2, ... in
    the order their rows are processed -- a given read is not kept at the
    same y level as the position changes (per the dot-plot's design: hover
    text, not y, carries read identity). Surviving reads are processed
    before subtracted ones, so surviving (blue) dots land at the bottom of
    the stack at every position.
    """
    reads_at: dict[int, list[tuple[str, bool]]] = defaultdict(list)
    ordered_rows = sorted(rows, key=lambda row: not row[3])
    for read_id, start, end, survived in ordered_rows:
        for position in range(start, end + 1):
            reads_at[position].append((read_id, survived))

    xs: list[int] = []
    ys: list[int] = []
    survived_flags: list[bool] = []
    read_ids: list[str] = []
    for position in sorted(reads_at):
        for y, (read_id, survived) in enumerate(reads_at[position]):
            xs.append(position)
            ys.append(y)
            survived_flags.append(survived)
            read_ids.append(read_id)
    return xs, ys, survived_flags, read_ids


SURVIVED_COLOR = "#1f77b4"
SUBTRACTED_COLOR = "#d62728"


def write_coverage_dot_plot(
    reference: str, rows: list[CoverageRow], output_path: Path
) -> None:
    """Interactive per-position stacked-dot coverage plot, as a Plotly HTML."""
    xs, ys, survived_flags, read_ids = _dot_plot_points(rows)
    fig = go.Figure()
    for survived, color, label in (
        (True, SURVIVED_COLOR, "Surviving reads"),
        (False, SUBTRACTED_COLOR, "Subtracted reads"),
    ):
        indices = [i for i, flag in enumerate(survived_flags) if flag is survived]
        if not indices:
            continue
        fig.add_trace(
            go.Scattergl(
                x=[xs[i] for i in indices],
                y=[ys[i] for i in indices],
                mode="markers",
                marker={"color": color, "size": 5, "opacity": 0.7},
                name=label,
                text=[read_ids[i] for i in indices],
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


def write_coverage_thumbnail(rows: list[CoverageRow], output_path: Path) -> None:
    """Small static PNG preview of the same coverage dot plot."""
    xs, ys, survived_flags, _ = _dot_plot_points(rows)
    colors = [SURVIVED_COLOR if flag else SUBTRACTED_COLOR for flag in survived_flags]
    fig, ax = plt.subplots(figsize=(2.4, 1.0))
    ax.scatter(xs, ys, c=colors, s=3, alpha=0.7, linewidths=0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=100)
    plt.close(fig)

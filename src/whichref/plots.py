from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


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

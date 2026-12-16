from __future__ import annotations

from pathlib import Path

import pytest

from whichref.pipeline import MergeResult
from whichref.plots import SUBTRACTED_COLOR
from whichref.report import _pluralize, write_cluster_report, write_merge_align_report


@pytest.mark.parametrize(
    ("count", "singular", "expected"),
    [
        (0, "read", "0 reads"),
        (1, "read", "1 read"),
        (2, "read", "2 reads"),
        (1, "reference", "1 reference"),
        (3, "reference", "3 references"),
        (426965, "read", "426,965 reads"),
        (1000, "reference", "1,000 references"),
    ],
)
def test_pluralize(count: int, singular: str, expected: str) -> None:
    assert _pluralize(count, singular) == expected


def test_write_merge_align_report(tmp_path: Path) -> None:
    result: MergeResult = {
        "bowtie2": {
            "rows": 10,
            "reads": 5,
            "references_matched": 2,
            "references_total": 3,
            "bam_path": tmp_path / "alignments" / "bowtie2" / "bowtie2.bam",
            "parquet_path": tmp_path / "alignments" / "bowtie2" / "bowtie2.parquet",
        },
    }
    output_path = tmp_path / "alignments" / "index.html"
    write_merge_align_report(result, output_path)

    html = output_path.read_text()
    assert "<html" in html
    assert "bowtie2" in html
    assert "10" in html
    assert "2/3" in html
    assert str(tmp_path / "alignments" / "bowtie2" / "bowtie2.parquet") in html


def test_write_merge_align_report_escapes_aligner_name(tmp_path: Path) -> None:
    result: MergeResult = {
        "<script>": {
            "rows": 1,
            "reads": 1,
            "references_matched": 1,
            "references_total": 1,
            "bam_path": tmp_path / "x.bam",
            "parquet_path": tmp_path / "x.parquet",
        },
    }
    output_path = tmp_path / "index.html"
    write_merge_align_report(result, output_path)
    html = output_path.read_text()
    assert html.count("<script>") == 1  # only the page template's own script tag
    assert "&lt;script&gt;" in html


def _member(
    reference: str,
    read_count: int,
    clusters_dir: Path,
    aligner: str,
    subtractions: str = "",
    original_read_count: int | None = None,
) -> dict:
    if original_read_count is None:
        original_read_count = read_count
    return {
        "reference": reference,
        "read_count": read_count,
        "original_read_count": original_read_count,
        "subtractions": subtractions,
        "coverage_breadth": 42.0,
        "coverage_min": 0,
        "coverage_max": read_count,
        "coverage_mean": read_count / 2,
        "coverage_median": read_count / 2,
        "coverage_sd": 1.0,
        "original_coverage_breadth": 84.0,
        "original_coverage_min": 1,
        "original_coverage_max": original_read_count,
        "original_coverage_mean": original_read_count / 2,
        "original_coverage_median": original_read_count / 2,
        "original_coverage_sd": 2.0,
        "coverage_plot_path": (
            clusters_dir / "coverage-dot-plots" / f"{aligner}_{reference}.html"
        ),
        "coverage_thumbnail_path": (
            clusters_dir / "coverage-dot-plots" / f"{aligner}_{reference}.png"
        ),
    }


def test_write_cluster_report(tmp_path: Path) -> None:
    clusters_dir = tmp_path / "clusters"
    result = {
        "bwa-mem": {
            "references": 3,
            "clusters": 2,
            "parquet_path": clusters_dir / "bwa-mem.parquet",
            "details": [
                {
                    "cluster_id": 0,
                    "members": [
                        _member("refA", 5, clusters_dir, "bwa-mem"),
                        _member("refB", 4, clusters_dir, "bwa-mem"),
                    ],
                    "heatmap_path": (
                        clusters_dir / "jaccard-heatmaps" / "bwa-mem_cluster0.png"
                    ),
                    "total_reads": 6,
                    "total_reads_original": 6,
                },
                {
                    "cluster_id": 1,
                    "members": [
                        _member(
                            "refC",
                            2,
                            clusters_dir,
                            "bwa-mem",
                            subtractions="3: all by cluster 5",
                            original_read_count=5,
                        )
                    ],
                    "heatmap_path": None,
                    "total_reads": 2,
                    "total_reads_original": 5,
                },
            ],
            "zero_after_subtraction": [
                {
                    "reference": "refD",
                    "original_read_count": 7,
                    "subtractions": "7: all by cluster 0",
                }
            ],
            "unmatched": ["refE", "refF"],
        },
    }
    output_path = clusters_dir / "index.html"
    write_cluster_report(result, output_path)

    html = output_path.read_text()
    assert "<html" in html
    assert "bwa-mem" in html
    assert "3" in html
    assert "2" in html
    assert str(clusters_dir / "bwa-mem.parquet") in html
    assert "refA" in html
    assert "refB" in html
    assert "refC" in html
    assert 'src="jaccard-heatmaps/bwa-mem_cluster0.png"' in html
    assert 'href="coverage-dot-plots/bwa-mem_refA.html"' in html
    assert 'src="coverage-dot-plots/bwa-mem_refA.png"' in html
    # 1 heatmap image + 1 thumbnail per member (3 members total).
    assert html.count("<img") == 4
    # The page numbers clusters from 1 (cluster_id 0/1 stay 0-indexed
    # everywhere else: file names, parquet, console output).
    assert "bwa-mem cluster 1: 2 references, 6 reads" in html
    assert "bwa-mem cluster 2: 1 reference, 5 reads, " in html
    assert (
        f'<span style="color: {SUBTRACTED_COLOR};">2 reads after subtraction</span>'
        in html
    )
    assert ">83.3<" in html  # refA: 5/6, no "%" sign
    assert ">66.7<" in html  # refB: 4/6
    assert ">100.0<" in html  # refC: 2/2
    # The embedded "by cluster 5" (cluster_id 5) is renumbered to 6 too.
    assert "3: all by cluster 6" in html
    assert 'class="mono"' in html

    # Cluster 1 never splits (nothing can be subtracted from it yet), so its
    # Read count cells show a single plain number.
    cluster1_start = html.index("bwa-mem cluster 1")
    cluster2_start = html.index("bwa-mem cluster 2")
    cluster1_html = html[cluster1_start:cluster2_start]
    assert "stacked" not in cluster1_html
    assert f'style="color: {SUBTRACTED_COLOR};"' not in cluster1_html

    # Cluster 2 did split (original 5 != current 2 for refC), so its cells
    # show both numbers, with the surviving one in the subtracted-reads color.
    cluster2_html = html[cluster2_start:]
    assert 'class="mono stacked"' in cluster2_html
    assert f'style="color: {SUBTRACTED_COLOR};"' in cluster2_html
    assert "<div>5</div>" in cluster2_html  # original_read_count
    assert f'<div style="color: {SUBTRACTED_COLOR};">2</div>' in cluster2_html
    assert "<details>" in html
    assert "References with zero reads after cluster subtraction (1)" in html
    assert "refD" in html
    # The embedded "by cluster 0" (cluster_id 0) is renumbered to 1.
    assert "7: all by cluster 1" in html
    assert "No matching reads (2)" in html
    assert "refE" in html
    assert "refF" in html
    assert "Coverage" in html
    assert '<th colspan="6">Coverage</th>' in html
    assert ">%<" in html
    assert ">Min<" in html
    assert ">Max<" in html
    assert ">Mean<" in html
    assert ">Median<" in html
    assert ">SD<" in html
    assert ">42.0<" in html  # coverage_breadth from the _member helper

    # Cluster 0 is formed before any subtraction can happen, so its member
    # table has no Subtractions column -- only cluster 2's table (display
    # number for cluster_id 1) and the zero-after-subtraction table should
    # contribute one.
    assert html.count("Subtractions</th>") == 2
    cluster1_start = html.index("bwa-mem cluster 1")
    cluster2_start = html.index("bwa-mem cluster 2")
    assert "Subtractions" not in html[cluster1_start:cluster2_start]


def test_write_cluster_report_formats_read_counts_with_commas(tmp_path: Path) -> None:
    clusters_dir = tmp_path / "clusters"
    result = {
        "bowtie2": {
            "references": 2,
            "clusters": 2,
            "parquet_path": clusters_dir / "bowtie2.parquet",
            "details": [
                {
                    "cluster_id": 0,
                    "members": [_member("refA", 426965, clusters_dir, "bowtie2")],
                    "heatmap_path": None,
                    "total_reads": 426965,
                    "total_reads_original": 426965,
                },
                {
                    "cluster_id": 1,
                    "members": [
                        _member(
                            "refB",
                            2000,
                            clusters_dir,
                            "bowtie2",
                            subtractions="3000: all by cluster 0",
                            original_read_count=5000,
                        )
                    ],
                    "heatmap_path": None,
                    "total_reads": 2000,
                    "total_reads_original": 5000,
                },
            ],
            "zero_after_subtraction": [],
            "unmatched": [],
        },
    }
    output_path = clusters_dir / "index.html"
    write_cluster_report(result, output_path)

    html = output_path.read_text()
    assert "bowtie2 cluster 1: 1 reference, 426,965 reads" in html
    # Plain (non-split) Read count cell.
    assert '<td class="mono">426,965</td>' in html
    # Split (stacked original/current) Read count cells.
    assert "<div>5,000</div>" in html
    assert f'<div style="color: {SUBTRACTED_COLOR};">2,000</div>' in html


def test_write_cluster_report_escapes_reference_name(tmp_path: Path) -> None:
    clusters_dir = tmp_path / "clusters"
    result = {
        "bowtie2": {
            "references": 1,
            "clusters": 1,
            "parquet_path": clusters_dir / "bowtie2.parquet",
            "details": [
                {
                    "cluster_id": 0,
                    "members": [_member("<script>", 1, clusters_dir, "bowtie2")],
                    "heatmap_path": None,
                    "total_reads": 1,
                    "total_reads_original": 1,
                },
            ],
            "zero_after_subtraction": [],
            "unmatched": [],
        },
    }
    output_path = clusters_dir / "index.html"
    write_cluster_report(result, output_path)
    html = output_path.read_text()
    assert html.count("<script>") == 1  # only the page template's own script tag
    assert "&lt;script&gt;" in html


def test_write_cluster_report_default_title(tmp_path: Path) -> None:
    clusters_dir = tmp_path / "clusters"
    result = {
        "bowtie2": {
            "references": 1,
            "clusters": 1,
            "parquet_path": clusters_dir / "bowtie2.parquet",
            "details": [
                {
                    "cluster_id": 0,
                    "members": [_member("refA", 1, clusters_dir, "bowtie2")],
                    "heatmap_path": None,
                    "total_reads": 1,
                    "total_reads_original": 1,
                },
            ],
            "zero_after_subtraction": [],
            "unmatched": [],
        },
    }
    output_path = clusters_dir / "index.html"
    write_cluster_report(result, output_path)
    html = output_path.read_text()
    assert "<title>whichref: cluster</title>" in html
    assert "<h1>whichref: cluster</h1>" in html


def test_write_cluster_report_custom_title(tmp_path: Path) -> None:
    clusters_dir = tmp_path / "clusters"
    result = {
        "bowtie2": {
            "references": 1,
            "clusters": 1,
            "parquet_path": clusters_dir / "bowtie2.parquet",
            "details": [
                {
                    "cluster_id": 0,
                    "members": [_member("refA", 1, clusters_dir, "bowtie2")],
                    "heatmap_path": None,
                    "total_reads": 1,
                    "total_reads_original": 1,
                },
            ],
            "zero_after_subtraction": [],
            "unmatched": [],
        },
    }
    output_path = clusters_dir / "index.html"
    write_cluster_report(result, output_path, title="Patient 42 <script>")
    html = output_path.read_text()
    assert "whichref: cluster" not in html
    assert "<title>Patient 42 &lt;script&gt;</title>" in html
    assert "<h1>Patient 42 &lt;script&gt;</h1>" in html


def test_write_cluster_report_handles_zero_read_cluster(tmp_path: Path) -> None:
    # A cluster-subtraction run can leave a reference with an empty read
    # set, still forming its own singleton cluster with total_reads == 0.
    clusters_dir = tmp_path / "clusters"
    result = {
        "bowtie2": {
            "references": 1,
            "clusters": 1,
            "parquet_path": clusters_dir / "bowtie2.parquet",
            "details": [
                {
                    "cluster_id": 0,
                    "members": [_member("refA", 0, clusters_dir, "bowtie2")],
                    "heatmap_path": None,
                    "total_reads": 0,
                    "total_reads_original": 0,
                },
            ],
            "zero_after_subtraction": [],
            "unmatched": [],
        },
    }
    output_path = clusters_dir / "index.html"
    write_cluster_report(result, output_path)
    html = output_path.read_text()
    assert ">0.0<" in html


def test_write_cluster_report_with_reference_metadata(tmp_path: Path) -> None:
    clusters_dir = tmp_path / "clusters"
    result = {
        "bowtie2": {
            "references": 2,
            "clusters": 2,
            "parquet_path": clusters_dir / "bowtie2.parquet",
            "details": [
                {
                    "cluster_id": 0,
                    "members": [_member("refA", 5, clusters_dir, "bowtie2")],
                    "heatmap_path": None,
                    "total_reads": 5,
                    "total_reads_original": 5,
                },
                {
                    "cluster_id": 1,
                    "members": [_member("refB", 3, clusters_dir, "bowtie2")],
                    "heatmap_path": None,
                    "total_reads": 3,
                    "total_reads_original": 3,
                },
            ],
            "zero_after_subtraction": [],
            "unmatched": [],
        },
    }
    output_path = clusters_dir / "index.html"
    write_cluster_report(
        result,
        output_path,
        metadata={"refA": {"species": "E. coli", "genome_size": "4600000"}},
        metadata_columns=["species", "genome_size"],
        metadata_is_numeric={"species": False, "genome_size": True},
    )

    html = output_path.read_text()
    # The page numbers clusters from 1 (cluster_id 0/1 stay 0-indexed
    # everywhere else).
    cluster1_start = html.index("bowtie2 cluster 1")
    cluster2_start = html.index("bowtie2 cluster 2")
    cluster1_html = html[cluster1_start:cluster2_start]
    cluster2_html = html[cluster2_start:]

    # refA is in the metadata file -> cluster 1's table gets the columns,
    # placed right after the Reference column.
    assert "<th rowspan=\"2\">species</th>" in cluster1_html
    assert "<th rowspan=\"2\">genome_size</th>" in cluster1_html
    assert "<td>E. coli</td>" in cluster1_html
    assert '<td class="mono">4600000</td>' in cluster1_html
    reference_index = cluster1_html.index("<td>refA</td>")
    species_index = cluster1_html.index("<td>E. coli</td>")
    read_count_index = cluster1_html.index('<td class="mono">5</td>')
    assert reference_index < species_index < read_count_index

    # refB has no metadata entry -> cluster 2's table gets no extra columns.
    assert "species" not in cluster2_html
    assert "genome_size" not in cluster2_html

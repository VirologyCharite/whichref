from __future__ import annotations

from pathlib import Path

from whichref.pipeline import AlignResult
from whichref.report import write_align_report, write_cluster_report


def test_write_align_report(tmp_path: Path) -> None:
    result: AlignResult = {
        "bowtie2": {
            "rows": 10,
            "reads": 5,
            "references_matched": 2,
            "references_total": 3,
            "sam_path": tmp_path / "alignments" / "bowtie2.sam",
            "parquet_path": tmp_path / "alignments" / "bowtie2.parquet",
        },
    }
    output_path = tmp_path / "alignments" / "index.html"
    write_align_report(result, output_path)

    html = output_path.read_text()
    assert "<html" in html
    assert "bowtie2" in html
    assert "10" in html
    assert "2/3" in html
    assert str(tmp_path / "alignments" / "bowtie2.parquet") in html


def test_write_align_report_escapes_aligner_name(tmp_path: Path) -> None:
    result: AlignResult = {
        "<script>": {
            "rows": 1,
            "reads": 1,
            "references_matched": 1,
            "references_total": 1,
            "sam_path": tmp_path / "x.sam",
            "parquet_path": tmp_path / "x.parquet",
        },
    }
    output_path = tmp_path / "index.html"
    write_align_report(result, output_path)
    html = output_path.read_text()
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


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
                        {"reference": "refA", "read_count": 5},
                        {"reference": "refB", "read_count": 4},
                    ],
                    "heatmap_path": clusters_dir / "bwa-mem_cluster0.png",
                    "total_reads": 6,
                },
                {
                    "cluster_id": 1,
                    "members": [{"reference": "refC", "read_count": 2}],
                    "heatmap_path": None,
                    "total_reads": 2,
                },
            ],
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
    assert 'src="bwa-mem_cluster0.png"' in html
    assert html.count("<img") == 1
    assert "Cluster 0: 2 references, 6 reads" in html
    assert "Cluster 1: 1 references, 2 reads" in html
    assert "83.3%" in html  # refA: 5/6
    assert "66.7%" in html  # refB: 4/6
    assert "100.0%" in html  # refC: 2/2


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
                    "members": [{"reference": "<script>", "read_count": 1}],
                    "heatmap_path": None,
                    "total_reads": 1,
                },
            ],
        },
    }
    output_path = clusters_dir / "index.html"
    write_cluster_report(result, output_path)
    html = output_path.read_text()
    assert "<script>" not in html
    assert "&lt;script&gt;" in html

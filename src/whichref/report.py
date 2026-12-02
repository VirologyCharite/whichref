from __future__ import annotations

import html
from pathlib import Path

from whichref.clustering import ClusterDetail, ClusterResult
from whichref.pipeline import AlignResult

_PAGE_TEMPLATE = """\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #1a1a1a; }}
  table {{ border-collapse: collapse; margin-top: 1rem; }}
  th, td {{ border: 1px solid #ccc; padding: 0.4rem 0.8rem; text-align: right; }}
  th {{ background: #f0f0f0; text-align: center; }}
  td:first-child, th:first-child {{ text-align: left; }}
  caption {{ text-align: left; font-weight: bold; margin-bottom: 0.5rem; }}
  .cluster {{ margin-top: 1.5rem; }}
  .cluster img {{ max-width: 500px; display: block; margin-top: 0.5rem; }}
</style>
</head>
<body>
<h1>{title}</h1>
{body}
</body>
</html>
"""


def write_align_report(result: AlignResult, output_path: Path) -> None:
    rows = "\n".join(
        "<tr>"
        f"<td>{html.escape(name)}</td>"
        f"<td>{summary['rows']}</td>"
        f"<td>{summary['reads']}</td>"
        f"<td>{summary['references_matched']}/{summary['references_total']}</td>"
        f"<td>{html.escape(str(summary['sam_path']))}</td>"
        f"<td>{html.escape(str(summary['parquet_path']))}</td>"
        "</tr>"
        for name, summary in result.items()
    )
    body = (
        "<table>"
        "<caption>Alignment summary</caption>"
        "<tr><th>Aligner</th><th>Rows</th><th>Reads</th>"
        "<th>References</th><th>SAM</th><th>Parquet</th></tr>"
        f"{rows}"
        "</table>"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_PAGE_TEMPLATE.format(title="whichref: align", body=body))


def _render_cluster_detail(detail: ClusterDetail, report_dir: Path) -> str:
    total_reads = detail["total_reads"]
    rows = "\n".join(
        f"<tr><td>{html.escape(member['reference'])}</td>"
        f"<td>{member['read_count']}</td>"
        f"<td>{member['read_count'] / total_reads * 100:.1f}%</td></tr>"
        for member in detail["members"]
    )
    table = (
        "<table><tr><th>Reference</th><th>Read count</th>"
        "<th>% of cluster reads</th></tr>"
        f"{rows}</table>"
    )
    image = ""
    heatmap_path = detail["heatmap_path"]
    if heatmap_path is not None:
        src = html.escape(heatmap_path.relative_to(report_dir).as_posix())
        image = f'<img src="{src}" alt="Jaccard similarity heatmap">'
    num_references = len(detail["members"])
    return (
        '<div class="cluster">'
        f"<h3>Cluster {detail['cluster_id']}: {num_references} references, "
        f"{total_reads} reads</h3>"
        f"{table}{image}"
        "</div>"
    )


def write_cluster_report(result: ClusterResult, output_path: Path) -> None:
    rows = "\n".join(
        "<tr>"
        f"<td>{html.escape(name)}</td>"
        f"<td>{summary['references']}</td>"
        f"<td>{summary['clusters']}</td>"
        f"<td>{html.escape(str(summary['parquet_path']))}</td>"
        "</tr>"
        for name, summary in result.items()
    )
    summary_table = (
        "<table>"
        "<caption>Clustering summary</caption>"
        "<tr><th>Aligner</th><th>References</th><th>Clusters</th>"
        "<th>Parquet</th></tr>"
        f"{rows}"
        "</table>"
    )
    report_dir = output_path.parent
    sections = "\n".join(
        f"<h2>{html.escape(name)}</h2>"
        + "\n".join(
            _render_cluster_detail(detail, report_dir)
            for detail in summary["details"]
        )
        for name, summary in result.items()
    )
    body = f"{summary_table}\n{sections}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_PAGE_TEMPLATE.format(title="whichref: cluster", body=body))

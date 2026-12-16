from __future__ import annotations

import html
import re
from pathlib import Path

from whichref.clustering import (
    ClusterDetail,
    ClusterMember,
    ClusterResult,
    ZeroReadEntry,
)
from whichref.pipeline import MergeResult
from whichref.plots import SUBTRACTED_COLOR

_CLUSTER_REFERENCE_RE = re.compile(r"cluster (\d+)")


def _display_cluster_id(cluster_id: int) -> int:
    """The page numbers clusters from 1; cluster_id itself stays 0-indexed
    everywhere else (file names, the console, the parquet output)."""
    return cluster_id + 1


def _renumber_subtraction_text(text: str) -> str:
    """Shift the 0-indexed "cluster N" references _format_subtractions
    bakes into its text to the 1-indexed numbers the page displays."""
    return _CLUSTER_REFERENCE_RE.sub(
        lambda match: f"cluster {int(match.group(1)) + 1}", text
    )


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
  .cluster .heatmap {{ max-width: 1000px; display: block; margin-top: 0.5rem; }}
  .thumbnail {{ max-width: 120px; max-height: 40px; vertical-align: middle; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
  .stacked div {{ line-height: 1.3; }}
  details {{ margin-top: 1.5rem; }}
  summary {{ cursor: pointer; list-style: none; font-weight: bold; }}
  summary::-webkit-details-marker {{ display: none; }}
  summary::before {{ content: "+ "; }}
  details[open] summary::before {{ content: "- "; }}
  details.aligner {{ margin-top: 2rem; }}
  .aligner-name {{ display: inline; }}
  th[data-sort] {{ cursor: pointer; user-select: none; }}
  .sort-icon::after {{
    content: "\\2195";
    opacity: 0.35;
    margin-left: 0.3rem;
    font-size: 0.75em;
  }}
  th[data-sort-dir="asc"] .sort-icon::after {{ content: "\\25b2"; opacity: 1; }}
  th[data-sort-dir="desc"] .sort-icon::after {{ content: "\\25bc"; opacity: 1; }}
</style>
</head>
<body>
<h1>{title}</h1>
{body}
<script>
document.querySelectorAll("th[data-sort]").forEach(function (th) {{
  th.addEventListener("click", function () {{
    var table = th.closest("table");
    var tbody = table.querySelector("tbody");
    var index = Array.prototype.indexOf.call(th.parentNode.children, th);
    var type = th.getAttribute("data-sort");
    var ascending = th.getAttribute("data-sort-dir") !== "asc";
    table.querySelectorAll("th[data-sort]").forEach(function (other) {{
      other.removeAttribute("data-sort-dir");
    }});
    th.setAttribute("data-sort-dir", ascending ? "asc" : "desc");
    var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
    rows.sort(function (a, b) {{
      var aText = a.children[index].textContent.trim();
      var bText = b.children[index].textContent.trim();
      var aVal = type === "number" ? parseFloat(aText) : aText.toLowerCase();
      var bVal = type === "number" ? parseFloat(bText) : bText.toLowerCase();
      if (aVal < bVal) return ascending ? -1 : 1;
      if (aVal > bVal) return ascending ? 1 : -1;
      return 0;
    }});
    rows.forEach(function (row) {{ tbody.appendChild(row); }});
  }});
}});
</script>
</body>
</html>
"""


def write_merge_align_report(result: MergeResult, output_path: Path) -> None:
    rows = "\n".join(
        "<tr>"
        f"<td>{html.escape(name)}</td>"
        f"<td>{summary['rows']}</td>"
        f"<td>{summary['reads']}</td>"
        f"<td>{summary['references_matched']}/{summary['references_total']}</td>"
        f"<td>{html.escape(str(summary['bam_path']))}</td>"
        f"<td>{html.escape(str(summary['parquet_path']))}</td>"
        "</tr>"
        for name, summary in result.items()
    )
    body = (
        "<table>"
        "<caption>Alignment summary</caption>"
        "<tr><th>Aligner</th><th>Rows</th><th>Reads</th>"
        "<th>References</th><th>BAM</th><th>Parquet</th></tr>"
        f"{rows}"
        "</table>"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        _PAGE_TEMPLATE.format(title="whichref: merge-align", body=body)
    )


def _pluralize(count: int, singular: str) -> str:
    noun = singular if count == 1 else f"{singular}s"
    return f"{count:,} {noun}"


def _stacked_cell(current: object, original: object, show_split: bool) -> str:
    """A <td> showing one number, or (original over current, current red)."""
    if not show_split:
        return f'<td class="mono">{current}</td>'
    return (
        '<td class="mono stacked">'
        f"<div>{original}</div>"
        f'<div style="color: {SUBTRACTED_COLOR};">{current}</div>'
        "</td>"
    )


def _render_metadata_cell(value: str, numeric: bool) -> str:
    cls = ' class="mono"' if numeric else ""
    return f"<td{cls}>{html.escape(value)}</td>"


def _render_member_row(
    member: ClusterMember,
    total_reads: int,
    report_dir: Path,
    show_subtractions: bool,
    show_split: bool,
    metadata: dict[str, dict[str, str]],
    metadata_columns: list[str],
    metadata_is_numeric: dict[str, bool],
) -> str:
    percentage = member["read_count"] / total_reads * 100 if total_reads else 0.0
    metadata_cells = "".join(
        _render_metadata_cell(
            metadata.get(member["reference"], {}).get(column, ""),
            metadata_is_numeric.get(column, False),
        )
        for column in metadata_columns
    )
    plot_href = html.escape(
        member["coverage_plot_path"].relative_to(report_dir).as_posix()
    )
    thumb_src = html.escape(
        member["coverage_thumbnail_path"].relative_to(report_dir).as_posix()
    )
    plot_cell = (
        f'<td><a href="{plot_href}">'
        f'<img class="thumbnail" src="{thumb_src}" alt="Coverage dot plot">'
        "</a></td>"
    )
    subtractions_cell = (
        f"<td>{html.escape(_renumber_subtraction_text(member['subtractions']))}</td>"
        if show_subtractions
        else ""
    )
    read_count_cell = _stacked_cell(
        f"{member['read_count']:,}", f"{member['original_read_count']:,}", show_split
    )
    breadth_cell = _stacked_cell(
        f"{member['coverage_breadth']:.1f}",
        f"{member['original_coverage_breadth']:.1f}",
        show_split,
    )
    min_cell = _stacked_cell(
        member["coverage_min"], member["original_coverage_min"], show_split
    )
    max_cell = _stacked_cell(
        member["coverage_max"], member["original_coverage_max"], show_split
    )
    mean_cell = _stacked_cell(
        f"{member['coverage_mean']:.1f}",
        f"{member['original_coverage_mean']:.1f}",
        show_split,
    )
    median_cell = _stacked_cell(
        f"{member['coverage_median']:.1f}",
        f"{member['original_coverage_median']:.1f}",
        show_split,
    )
    sd_cell = _stacked_cell(
        f"{member['coverage_sd']:.1f}",
        f"{member['original_coverage_sd']:.1f}",
        show_split,
    )
    return (
        "<tr>"
        f"<td>{html.escape(member['reference'])}</td>"
        f"{metadata_cells}"
        f"{read_count_cell}"
        f'<td class="mono">{percentage:.1f}</td>'
        f"{breadth_cell}{min_cell}{max_cell}{mean_cell}{median_cell}{sd_cell}"
        f"{plot_cell}"
        f"{subtractions_cell}"
        "</tr>"
    )


def _render_cluster_detail(
    detail: ClusterDetail,
    report_dir: Path,
    metadata: dict[str, dict[str, str]],
    metadata_columns: list[str],
    metadata_is_numeric: dict[str, bool],
    aligner: str,
) -> str:
    total_reads = detail["total_reads"]
    total_reads_original = detail["total_reads_original"]
    # Cluster 0 is formed before any subtraction has happened, so its
    # members' original and current counts are always identical; any other
    # cluster only needs the split display if subtraction actually changed
    # its totals.
    show_split = total_reads_original != total_reads
    # The first cluster is formed before any subtraction has happened, so
    # none of its members can have anything subtracted -- omit the column.
    show_subtractions = detail["cluster_id"] != 0
    member_refs = [member["reference"] for member in detail["members"]]
    relevant_columns = (
        metadata_columns if any(ref in metadata for ref in member_refs) else []
    )
    rows = "\n".join(
        _render_member_row(
            member,
            total_reads,
            report_dir,
            show_subtractions,
            show_split,
            metadata,
            relevant_columns,
            metadata_is_numeric,
        )
        for member in detail["members"]
    )
    metadata_header = "".join(
        f'<th rowspan="2">{html.escape(column)}</th>' for column in relevant_columns
    )
    header_row1 = (
        '<tr><th rowspan="2">Reference</th>'
        f"{metadata_header}"
        '<th rowspan="2" class="mono">Read count</th>'
        '<th rowspan="2" class="mono">% of cluster reads</th>'
        '<th colspan="6">Coverage</th>'
        '<th rowspan="2">Plot</th>'
        + ('<th rowspan="2">Subtractions</th>' if show_subtractions else "")
        + "</tr>"
    )
    header_row2 = (
        '<tr><th class="mono">%</th>'
        '<th class="mono">Min</th><th class="mono">Max</th>'
        '<th class="mono">Mean</th><th class="mono">Median</th>'
        '<th class="mono">SD</th></tr>'
    )
    table = f"<table>{header_row1}{header_row2}{rows}</table>"
    image = ""
    heatmap_path = detail["heatmap_path"]
    if heatmap_path is not None:
        src = html.escape(heatmap_path.relative_to(report_dir).as_posix())
        image = f'<img class="heatmap" src="{src}" alt="Jaccard similarity heatmap">'
    num_references = len(detail["members"])
    references_text = _pluralize(num_references, "reference")
    if show_split:
        reads_text = (
            f"{_pluralize(total_reads_original, 'read')}, "
            f'<span style="color: {SUBTRACTED_COLOR};">'
            f"{_pluralize(total_reads, 'read')} after subtraction</span>"
        )
    else:
        reads_text = _pluralize(total_reads, "read")
    cluster_number = _display_cluster_id(detail["cluster_id"])
    return (
        '<div class="cluster">'
        f"<h3>{html.escape(aligner)} cluster {cluster_number}: "
        f"{references_text}, {reads_text}</h3>"
        f"{table}{image}"
        "</div>"
    )


def _render_zero_after_subtraction(entries: list[ZeroReadEntry]) -> str:
    if not entries:
        return ""
    rows = "\n".join(
        f"<tr><td>{html.escape(entry['reference'])}</td>"
        f'<td class="mono">{entry["original_read_count"]}</td>'
        "<td>"
        f"{html.escape(_renumber_subtraction_text(entry['subtractions']))}"
        "</td></tr>"
        for entry in entries
    )
    table = (
        "<table><thead><tr>"
        '<th data-sort="text">Reference<span class="sort-icon"></span></th>'
        '<th class="mono" data-sort="number">Original read count'
        '<span class="sort-icon"></span></th>'
        "<th>Subtractions</th>"
        "</tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )
    return (
        "<details><summary>References with zero reads after cluster "
        f"subtraction ({len(entries)})</summary>{table}</details>"
    )


def _render_unmatched(references: list[str]) -> str:
    if not references:
        return ""
    rows = "\n".join(f"<tr><td>{html.escape(ref)}</td></tr>" for ref in references)
    table = f"<table><tr><th>Reference</th></tr>{rows}</table>"
    return (
        f"<details><summary>No matching reads ({len(references)})</summary>"
        f"{table}</details>"
    )


def write_cluster_report(
    result: ClusterResult,
    output_path: Path,
    metadata: dict[str, dict[str, str]] | None = None,
    metadata_columns: list[str] | None = None,
    metadata_is_numeric: dict[str, bool] | None = None,
    title: str | None = None,
) -> None:
    metadata = metadata or {}
    metadata_columns = metadata_columns or []
    metadata_is_numeric = metadata_is_numeric or {}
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
        '<details open class="aligner">'
        f'<summary><h2 class="aligner-name">{html.escape(name)}</h2></summary>'
        + "\n".join(
            _render_cluster_detail(
                detail,
                report_dir,
                metadata,
                metadata_columns,
                metadata_is_numeric,
                name,
            )
            for detail in summary["details"]
        )
        + _render_zero_after_subtraction(summary["zero_after_subtraction"])
        + _render_unmatched(summary["unmatched"])
        + "</details>"
        for name, summary in result.items()
    )
    body = f"{summary_table}\n{sections}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    page_title = html.escape(title) if title else "whichref: cluster"
    output_path.write_text(_PAGE_TEMPLATE.format(title=page_title, body=body))

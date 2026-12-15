"""Citation graph construction and self-contained PyVis rendering."""

from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path
from typing import Any

import networkx as nx
from pyvis.network import Network

from .db import Database

_DOMAIN_COLORS = [
    "#2563eb",
    "#dc2626",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#0891b2",
    "#be185d",
    "#65a30d",
    "#9333ea",
    "#475569",
]


def _domain_color(domain: str | None) -> str:
    if not domain:
        return "#64748b"
    digest = hashlib.sha1(domain.encode("utf-8")).digest()
    return _DOMAIN_COLORS[int.from_bytes(digest[:2], "little") % len(_DOMAIN_COLORS)]


def _short_title(title: str, limit: int = 42) -> str:
    title = " ".join((title or "").split())
    if len(title) <= limit:
        return title
    return title[: limit - 1].rstrip() + "…"


def _tooltip(document: dict[str, Any], cited_by: int) -> str:
    authors = ", ".join(document.get("authors") or [])
    lines = [
        f"<b>{html.escape(document.get('title') or '')}</b>",
        html.escape(authors[:300]),
        " · ".join(
            str(part)
            for part in (
                document.get("year"),
                document.get("venue"),
                document.get("domain"),
            )
            if part
        ),
        f"DOI: {html.escape(document.get('doi') or '—')}",
        f"本库内被引用: {cited_by}",
    ]
    return "<br>".join(line for line in lines if line)


def build_citation_graph(db: Database, *, include_external: bool = False) -> nx.DiGraph:
    graph = nx.DiGraph()
    documents = db.list_documents(limit=100000, include_full_text=False)
    for document in documents:
        node_id = f"doc:{document['id']}"
        graph.add_node(
            node_id,
            kind="document",
            doc_id=int(document["id"]),
            title=document["title"],
            year=document.get("year"),
            venue=document.get("venue"),
            authors=document.get("authors") or [],
            domain=document.get("domain"),
            doi=document.get("doi"),
        )

    for edge in db.citation_edges():
        source = f"doc:{edge['source_doc_id']}"
        target = f"doc:{edge['target_doc_id']}"
        if source in graph and target in graph:
            graph.add_edge(source, target, kind="citation", resolved_by=edge.get("resolved_by"))

    if include_external:
        grouped: dict[str, dict[str, Any]] = {}
        for reference in db.unresolved_references():
            doi = str(reference.get("doi") or "").strip().casefold()
            if doi:
                key = f"external:doi:{doi}"
                label = f"[未收录] DOI {doi}"
            else:
                key = f"external:ref:{reference['id']}"
                raw = " ".join(str(reference.get("raw") or "").split())
                label = f"[未收录] {_short_title(raw, 64)}"
            entry = grouped.setdefault(
                key,
                {
                    "label": label,
                    "title": str(reference.get("raw") or ""),
                    "doi": doi or None,
                    "sources": set(),
                },
            )
            entry["sources"].add(int(reference["source_doc_id"]))
        for key, entry in grouped.items():
            graph.add_node(
                key,
                kind="external",
                title=entry["title"],
                label=entry["label"],
                doi=entry["doi"],
            )
            for source_id in entry["sources"]:
                source = f"doc:{source_id}"
                if source in graph:
                    graph.add_edge(source, key, kind="external_reference")

    return graph


def graph_stats(graph: nx.DiGraph) -> dict[str, Any]:
    internal_nodes = [node for node, data in graph.nodes(data=True) if data.get("kind") == "document"]
    internal_edges = [
        (source, target)
        for source, target, data in graph.edges(data=True)
        if data.get("kind") == "citation"
    ]
    citations = {}
    for node in internal_nodes:
        citations[node] = sum(
            1 for source, target in internal_edges if target == node
        )
    top = sorted(citations.items(), key=lambda item: item[1], reverse=True)[:5]
    top_docs = [
        {
            "doc_id": graph.nodes[node].get("doc_id"),
            "title": graph.nodes[node].get("title"),
            "cited_by": count,
        }
        for node, count in top
        if count > 0
    ]
    return {
        "nodes": graph.number_of_nodes(),
        "internal_documents": len(internal_nodes),
        "edges": graph.number_of_edges(),
        "internal_citations": len(internal_edges),
        "top_cited": top_docs,
    }


def graph_to_json(graph: nx.DiGraph) -> dict[str, Any]:
    return {
        "nodes": [
            {"id": node, **{key: value for key, value in data.items()}}
            for node, data in graph.nodes(data=True)
        ],
        "edges": [
            {"source": source, "target": target, **data}
            for source, target, data in graph.edges(data=True)
        ],
        "stats": graph_stats(graph),
    }


def render_graph_html(
    graph: nx.DiGraph,
    *,
    height: str = "760px",
    include_select_menu: bool = False,
) -> str:
    """Return one self-contained HTML file (vis-network JS is inlined)."""

    network = Network(
        height=height,
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#0f172a",
        select_menu=include_select_menu,
        filter_menu=False,
        cdn_resources="in_line",
    )
    network.heading = ""

    in_degree = dict(graph.in_degree())
    for node, data in graph.nodes(data=True):
        if data.get("kind") == "external":
            raw = " ".join(str(data.get("title") or "").split())
            network.add_node(
                node,
                label=str(data.get("label") or "未收录"),
                shape="diamond",
                color={"background": "#e2e8f0", "border": "#94a3b8"},
                borderWidth=1,
                size=10,
                title=html.escape(raw[:600]),
            )
            continue

        cited_by = int(in_degree.get(node, 0))
        year = data.get("year")
        label = _short_title(str(data.get("title") or ""), 30)
        if year:
            label += f"\n({year})"
        network.add_node(
            node,
            label=label,
            shape="dot",
            color={
                "background": _domain_color(data.get("domain")),
                "border": "#ffffff",
                "highlight": {"background": "#facc15", "border": "#111827"},
            },
            borderWidth=2,
            size=15 + min(24, cited_by * 4),
            title=_tooltip(data, cited_by),
            group=str(data.get("domain") or "未分类"),
        )

    for source, target, data in graph.edges(data=True):
        if data.get("kind") == "external_reference":
            network.add_edge(
                source,
                target,
                color={"color": "#cbd5e1", "opacity": 0.6},
                width=1,
                arrows={"to": {"enabled": True, "scaleFactor": 0.4}},
                title="引用的文献尚未收录",
            )
        else:
            network.add_edge(
                source,
                target,
                color={"color": "#94a3b8", "opacity": 0.55},
                width=1.2,
                arrows={"to": {"enabled": True, "scaleFactor": 0.6}},
                title="A → B 表示 A 引用了 B",
            )

    network.set_options(
        json.dumps(
            {
                "nodes": {
                    "font": {"size": 14, "face": "Segoe UI, Microsoft YaHei, sans-serif"},
                    "scaling": {"min": 14, "max": 50},
                },
                "edges": {
                    "smooth": {"enabled": True, "type": "dynamic"},
                    "font": {"size": 10},
                },
                "physics": {
                    "barnesHut": {
                        "gravitationalConstant": -7500,
                        "centralGravity": 0.18,
                        "springLength": 160,
                        "springConstant": 0.035,
                        "damping": 0.12,
                    },
                    "stabilization": {"enabled": True, "iterations": 200},
                },
                "interaction": {
                    "hover": True,
                    "tooltipDelay": 120,
                    "navigationButtons": True,
                    "keyboard": True,
                },
            }
        )
    )
    page = network.generate_html()
    # PyVis always emits two Bootstrap CDN tags, even when all vis-network
    # resources are inlined.  The graph does not use Bootstrap components, so
    # removing them makes the HTML genuinely offline/self-contained.
    page = re.sub(
        r'<link[^>]*cdn\.jsdelivr\.net/npm/bootstrap[^>]*>',
        "",
        page,
        flags=re.IGNORECASE | re.DOTALL,
    )
    page = re.sub(
        r'<script[^>]*src="https://cdn\.jsdelivr\.net/npm/bootstrap[^>]*>\s*</script>',
        "",
        page,
        flags=re.IGNORECASE | re.DOTALL,
    )
    legend = _render_legend(graph)
    if legend:
        page = page.replace("<body>", "<body>\n" + legend, 1)
    return page


def _render_legend(graph: nx.DiGraph) -> str:
    domains = top_domains(graph)[:8]
    swatches = "".join(
        f'<span style="display:inline-flex;align-items:center;margin:0 0.6rem 0.25rem 0;">'
        f'<span style="width:0.65rem;height:0.65rem;border-radius:50%;background:{_domain_color(domain)};'
        f'display:inline-block;margin-right:0.25rem;"></span>{html.escape(domain)}</span>'
        for domain, _count in domains
    )
    return f"""
    <div style="position:fixed;left:12px;bottom:12px;z-index:1000;max-width:calc(100% - 24px);
                background:rgba(255,255,255,0.94);border:1px solid #e2e8f0;border-radius:0.6rem;
                padding:0.55rem 0.75rem;font-size:0.78rem;color:#334155;
                box-shadow:0 4px 14px rgba(15,23,42,0.12);font-family:Segoe UI,Microsoft YaHei,sans-serif;">
      <div style="font-size:0.92rem;font-weight:700;color:#0f172a;margin-bottom:0.25rem;">
        文献引用网络
      </div>
      <div style="margin-bottom:0.25rem;">
        箭头 A → B 表示 A 引用 B · 节点越大表示本库内被引越多
      </div>
      <div>{swatches}</div>
    </div>
    """



def write_graph_html(graph: nx.DiGraph, output_path: str | Path, **kwargs: Any) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_graph_html(graph, **kwargs), encoding="utf-8")
    return path


def top_domains(graph: nx.DiGraph) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for _, data in graph.nodes(data=True):
        if data.get("kind") != "document":
            continue
        domain = str(data.get("domain") or "未分类")
        counts[domain] = counts.get(domain, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))

"""Memory graph: built from the live SQLite records (entities, memories, memory_relationships)."""
from __future__ import annotations

import html as _html
from typing import Iterable, Optional

import networkx as nx
from pyvis.network import Network
from sqlalchemy import select
from sqlalchemy.orm import Session

from database import REL_TYPES, Memory, MemoryRelationship

REL_STYLE = {   # colour, dashed?, width
    "SUPERSEDES": ("#94a3b8", False, 2),
    "CONTRADICTS": ("#ef4444", True, 3),
    "SUPPORTS": ("#22c55e", False, 2),
    "DEPENDS_ON": ("#a78bfa", False, 3),
    "RELATED_TO": ("#60a5fa", True, 1.5),
}
STATUS_COLOR = {"ACTIVE": "#3b82f6", "SCHEDULED": "#06b6d4", "SUPERSEDED": "#64748b", "EXPIRED": "#475569",
                "PENDING_REVIEW": "#f59e0b", "REJECTED": "#7f1d1d"}
ENTITY_COLOR = "#8b5cf6"


def build_nx(session: Session, statuses: Optional[Iterable[str]] = None, rel_types: Optional[Iterable[str]] = None,
             entities: Optional[Iterable[str]] = None) -> nx.MultiDiGraph:
    statuses = set(statuses or STATUS_COLOR)
    rel_types = set(rel_types or REL_TYPES)
    ents = {e.lower() for e in entities} if entities else None
    g = nx.MultiDiGraph()
    mems = {m.id: m for m in session.scalars(select(Memory).where(Memory.status != "DELETED"))
            if m.status in statuses and (ents is None or m.entity_key in ents)}
    for m in mems.values():
        ek = f"E:{m.entity_key}"
        if ek not in g:
            g.add_node(ek, kind="entity", label=m.entity)
        g.add_node(f"M:{m.id}", kind="memory", memory=m)
        g.add_edge(ek, f"M:{m.id}", rel="HAS_MEMORY")
    for r in session.scalars(select(MemoryRelationship)):
        if r.rel_type in rel_types and r.from_memory_id in mems and r.to_memory_id in mems:
            g.add_edge(f"M:{r.from_memory_id}", f"M:{r.to_memory_id}", rel=r.rel_type, note=r.note)
    return g


def graph_stats(g: nx.MultiDiGraph) -> dict:
    mem_nodes = [n for n, d in g.nodes(data=True) if d["kind"] == "memory"]
    rel_edges = [d["rel"] for _, _, d in g.edges(data=True) if d["rel"] != "HAS_MEMORY"]
    sup = nx.DiGraph([(u, v) for u, v, d in g.edges(data=True) if d["rel"] == "SUPERSEDES"])
    longest = nx.dag_longest_path_length(sup) + 1 if sup.number_of_nodes() and nx.is_directed_acyclic_graph(sup) else 0
    return {"entities": sum(1 for _, d in g.nodes(data=True) if d["kind"] == "entity"),
            "memories": len(mem_nodes), "relationships": len(rel_edges),
            "by_type": {t: rel_edges.count(t) for t in REL_TYPES},
            "longest_supersession_chain": longest,
            "connected_components": nx.number_weakly_connected_components(g) if g.number_of_nodes() else 0}


def _short(m: Memory) -> str:
    return f"{m.attribute.replace('_', ' ')}: {m.value}" + ("" if m.context == "general" else f" [{m.context}]")


def render_html(g: nx.MultiDiGraph, height: str = "640px") -> str:
    net = Network(height=height, width="100%", directed=True, bgcolor="#0b1020", font_color="#e2e8f0",
                  cdn_resources="in_line")
    for n, d in g.nodes(data=True):
        if d["kind"] == "entity":
            net.add_node(n, label=d["label"], color={"background": ENTITY_COLOR, "border": "#c4b5fd"}, shape="dot", size=26,
                         title=f"Entity: {_html.escape(d['label'])}", font={"size": 16, "color": "#f8fafc"})
        else:
            m = d["memory"]
            e = _html.escape
            tip = (f"#{m.id} {e(m.entity)}\n{e(m.attribute)} = {e(m.value)}\ncontext: {e(m.context)}\nstatus: {m.status}"
                   f"\nconfidence: {m.confidence:.2f} ({m.verification_status})\nvalid: {m.valid_from} -> {m.valid_until or 'open'}"
                   f"\nsource: {e(m.source.name)}")
            net.add_node(n, label=f"#{m.id} {_short(m)}"[:44], title=tip, shape="box",
                         color={"background": STATUS_COLOR.get(m.status, "#334155"), "border": "#0f172a"},
                         font={"size": 12, "color": "#f8fafc"}, borderWidth=1)
    for u, v, d in g.edges(data=True):
        if d["rel"] == "HAS_MEMORY":
            net.add_edge(u, v, color="#334155", width=1, arrows="", physics=True)
        else:
            col, dashed, w = REL_STYLE[d["rel"]]
            net.add_edge(u, v, color=col, width=w, dashes=dashed, label=d["rel"], arrows="to",
                         title=f"{d['rel']}: {_html.escape(d.get('note', '') or '')}", font={"size": 9, "color": col, "strokeWidth": 0})
    net.set_options('{"physics":{"solver":"forceAtlas2Based","forceAtlas2Based":{"gravitationalConstant":-70,"springLength":110},'
                    '"stabilization":{"iterations":150}},"interaction":{"hover":true,"tooltipDelay":100}}')
    return net.generate_html(notebook=False)

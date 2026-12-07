from sqlalchemy import select
from database import Memory, Relationship
COLORS={"SUPERSEDES":"#38bdf8","CONTRADICTS":"#f87171","SUPPORTS":"#4ade80","DEPENDS_ON":"#c084fc","RELATED_TO":"#94a3b8"}
def graph_data(session):
    memories=list(session.scalars(select(Memory))); rels=list(session.scalars(select(Relationship)))
    return {"memories":memories,"relationships":rels,"colors":COLORS}
def build_pyvis(session):
    from pyvis.network import Network
    data=graph_data(session); net=Network(height="560px",width="100%",bgcolor="#0b1020",font_color="#e2e8f0",directed=True)
    known=set()
    for m in data["memories"]:
        e="entity:"+m.entity
        if e not in known: net.add_node(e,label=m.entity,color="#8b5cf6",shape="dot",title="Entity"); known.add(e)
        color="#38bdf8" if m.status=="active" else "#64748b"
        net.add_node("m:"+str(m.id),label=f"{m.attribute}: {m.value[:35]}",color=color,shape="box",title=f"{m.context} · {m.status} · confidence {m.confidence:.0%}"); net.add_edge(e,"m:"+str(m.id),color="#334155")
    for r in data["relationships"]:
        net.add_edge("m:"+str(r.from_memory_id),"m:"+str(r.to_memory_id),label=r.relation_type,color=data["colors"].get(r.relation_type,"#94a3b8"),arrows="to",title=r.explanation)
    return net

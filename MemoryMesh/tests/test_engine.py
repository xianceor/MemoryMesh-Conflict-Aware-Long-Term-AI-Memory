import pytest
from datetime import datetime
from database import Base, engine, SessionLocal, Memory, Relationship, ConflictEvent, DecisionLog
from memory_engine import add_memory, add_relationship, create_source, resolve_review
from temporal_engine import at_date
from retrieval_engine import retrieve
from graph_engine import graph_data
from seed_data import reset_demo_data, run_scenario

@pytest.fixture(autouse=True)
def clean_db():
    Base.metadata.drop_all(engine); Base.metadata.create_all(engine)
    yield
    Base.metadata.drop_all(engine)
def add(s,e="Node",a="runtime",v="Python 3.10",c="prod",conf=.7,date="2025-01-01",force=False,original=None):
    src=create_source(s,"user_input","test input","unverified")
    return add_memory(s,e,a,v,c,src,conf,datetime.fromisoformat(date),original_input=original or v,force_update=force)
def test_create_and_provenance():
    with SessionLocal() as s:
        r=add(s); s.commit(); assert r["memory"].source_id and r["memory"].original_input=="Python 3.10"
def test_duplicate_rejected():
    with SessionLocal() as s:
        add(s); r=add(s,v="Python 3.10"); assert r["outcome"]=="REJECT"
        assert '"value": "Python 3.10"' in s.query(DecisionLog).filter_by(outcome="REJECT").one().incoming_snapshot
def test_replace_and_historical_validity():
    with SessionLocal() as s:
        add(s,conf=.7); r=add(s,v="Python 3.12",conf=.98,date="2025-03-01"); s.commit()
        assert r["outcome"]=="REPLACE" and r["memory"].status=="active"
        assert len(at_date(s,"Node","runtime",datetime(2025,2,1)))==1
        assert at_date(s,"Node","runtime",datetime(2025,2,1))[0].value=="Python 3.10"
        assert at_date(s,"Node","runtime",datetime(2025,4,1))[0].value=="Python 3.12"
def test_modify_preserves_old():
    with SessionLocal() as s:
        old=add(s,a="deadline",v="Dec 20"); r=add(s,a="deadline",v="Dec 22",force=True,date="2025-01-02"); s.commit()
        assert r["outcome"]=="MODIFY" and s.get(Memory,old["memory"].id).status=="modified"
def test_contextual_coexist():
    with SessionLocal() as s:
        add(s,c="production"); r=add(s,c="development",v="Python 3.12"); assert r["outcome"]=="COEXIST"
def test_contradiction_and_review_resolution():
    with SessionLocal() as s:
        add(s,a="backup",v="daily"); r=add(s,a="backup",v="weekly",conf=.55); s.commit()
        assert r["outcome"]=="REVIEW_REQUIRED" and s.query(Relationship).filter_by(relation_type="CONTRADICTS").count()==1
        ev=s.query(ConflictEvent).one(); assert resolve_review(s,ev.id,"resolve"); s.commit(); assert ev.resolution_status=="resolve"
def test_invalid_input_rejected():
    with SessionLocal() as s:
        assert add_memory(s,"","a","v")["outcome"]=="REJECT"
        invalid=s.query(DecisionLog).filter_by(outcome="REJECT").one()
        assert invalid.source_id is not None and '"attribute": "a"' in invalid.incoming_snapshot
        assert add_memory(s,"Node","runtime","v",confidence="not a number")["outcome"]=="REJECT"
        assert add_memory(s,"Node","runtime","v",valid_from="not a date")["outcome"]=="REJECT"
def test_low_confidence_review():
    with SessionLocal() as s:
        r=add(s,conf=.3,original="might possibly be true"); assert r["outcome"]=="REVIEW_REQUIRED" and r["memory"].review_required
def test_query_retrieval():
    with SessionLocal() as s:
        add(s); result=retrieve(s,"What runtime does Node use?"); assert result["memories"] and "Python 3.10" in result["answer"]
        assert not retrieve(s,"",when="bad date")["memories"]
        assert "date is invalid" in retrieve(s,"runtime",when="bad date")["answer"]
def test_relationship_dependency_storage():
    with SessionLocal() as s:
        old=add(s); add(s,v="Python 3.12",conf=.99,date="2025-02-01"); s.commit()
        assert s.query(Relationship).filter_by(relation_type="SUPERSEDES").count()==1

def test_explicit_modify_can_change_attribute_and_context():
    with SessionLocal() as s:
        old=add(s,e="Server A",a="runtime",v="Python 3.10",c="production")
        src=create_source(s,"user_input","correction","unverified")
        result=add_memory(s,"Server A","runtime version","Python 3.12","production EU",src,.7,
                          datetime(2025,2,1),original_input="Correction",force_update=True,
                          modify_memory_id=old["memory"].id)
        s.commit()
        previous=s.get(Memory,old["memory"].id)
        assert result["outcome"]=="MODIFY" and result["memory"].version_of==previous.id
        assert (result["memory"].attribute,result["memory"].context)==("runtime version","production EU")
        assert previous.status=="modified" and previous.valid_until==datetime(2025,2,1)

def test_retrieval_current_history_and_month_are_temporal():
    with SessionLocal() as s:
        add(s,e="Server A",a="runtime",v="Python 3.10",date="2025-01-01")
        add(s,e="Server A",a="runtime",v="Python 3.12",conf=.99,date="2025-03-01")
        current=retrieve(s,"What runtime does Server A currently use?")
        january=retrieve(s,"What runtime did Server A use in January?")
        history=retrieve(s,"Show Server A runtime history")
        assert [m.value for m in current["memories"]]==["Python 3.12"]
        assert [m.value for m in january["memories"]]==["Python 3.10"]
        assert {m.value for m in history["memories"]}=={"Python 3.10","Python 3.12"}

def test_retrieval_surfaces_conflict_and_provenance():
    with SessionLocal() as s:
        add(s,e="Database",a="backup frequency",v="daily",c="production",conf=.65)
        add(s,e="Database",a="backup frequency",v="weekly",c="production",conf=.55,date="2025-01-02")
        conflict=retrieve(s,"Show Database contradictions")
        source=retrieve(s,"What is the source for Database backup frequency?")
        assert {m.value for m in conflict["memories"]}=={"daily","weekly"}
        assert len(source["memories"])==2 and "source test input" in source["answer"]

def test_future_version_keeps_old_value_current_until_effective_date():
    with SessionLocal() as s:
        old=add(s,e="Server A",v="Python 3.10",date="2025-01-01")
        future=add(s,e="Server A",v="Python 3.12",conf=.99,date="2030-03-01")
        assert future["outcome"]=="REPLACE"
        assert old["memory"].valid_until==datetime(2030,3,1)
        assert at_date(s,"Server A","runtime",datetime(2029,1,1))[0].value=="Python 3.10"
        assert at_date(s,"Server A","runtime",datetime(2030,4,1))[0].value=="Python 3.12"

def test_partial_validity_collision_requires_review_and_resolves_without_bad_interval():
    with SessionLocal() as s:
        old=add(s,e="Server A",v="Python 3.10",date="2025-01-01")
        src=create_source(s,"user_input","temporary migration","unverified")
        result=add_memory(s,"Server A","runtime","Python 3.12","prod",src,.95,
            datetime(2026,3,1),datetime(2026,3,10),"temporary migration")
        assert result["outcome"]=="REVIEW_REQUIRED"
        event=s.query(ConflictEvent).one()
        assert resolve_review(s,event.id,"resolve")
        s.commit()
        assert old["memory"].valid_until==datetime(2026,3,1)
        assert at_date(s,"Server A","runtime",datetime(2026,3,5))[0].value=="Python 3.12"
        assert at_date(s,"Server A","runtime",datetime(2026,3,15))[0].value=="Python 3.10"
        assert all(m.valid_until is None or m.valid_until>m.valid_from for m in s.query(Memory).all())

@pytest.mark.parametrize("kind",["SUPERSEDES","CONTRADICTS","SUPPORTS","DEPENDS_ON","RELATED_TO"])
def test_all_relationship_types_can_be_authored(kind):
    with SessionLocal() as s:
        a=add(s,v="Python 3.10")["memory"]
        b=add(s,e="Node B",v="Python 3.12")["memory"]
        rel=add_relationship(s,a.id,b.id,kind,"explicit graph relation"); s.commit()
        assert rel.relation_type==kind and rel.explanation=="explicit graph relation"
        data=graph_data(s)
        assert {m.id for m in data["memories"]}>={a.id,b.id}
        assert rel.id in {item.id for item in data["relationships"]}

@pytest.mark.parametrize("name,expected", [
    ("Version Update","REPLACE"),("Contextual Coexistence","COEXIST"),
    ("Contradictory Information","REVIEW_REQUIRED"),("Duplicate Detection","REJECT"),
    ("Low Confidence","REVIEW_REQUIRED"),("Memory Modification","MODIFY")])
def test_demo_scenarios_run_real_engine(name,expected):
    with SessionLocal() as s:
        reset_demo_data(s)
        results=run_scenario(s,name)
        assert results[-1]["outcome"]==expected
        assert results[-1]["memory"] is not None
        assert s.query(Memory).filter_by(entity=results[-1]["memory"].entity).count()>=1

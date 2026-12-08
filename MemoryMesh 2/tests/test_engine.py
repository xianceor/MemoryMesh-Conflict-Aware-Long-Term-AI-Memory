from datetime import date

import pytest
from sqlalchemy import select, func
from sqlalchemy.exc import IntegrityError

from database import (ConflictEvent, DecisionLog, Memory, MemoryRelationship, MemoryVersion, Source)
from memory_engine import ParseError, parse_statement

D = date


def mems(s, **kw):
    return list(s.scalars(select(Memory).filter_by(**kw).order_by(Memory.id)))


# 1. memory creation ------------------------------------------------------------------
def test_memory_creation_text(eng, session):
    r = eng.ingest_text("Server A uses Python 3.10.", valid_from=D(2025, 1, 15))
    m = session.get(Memory, r.memory_id)
    assert r.decision == "ADD" and m.status == "ACTIVE"
    assert (m.entity, m.attribute, m.value, m.context) == ("Server A", "programming_language", "Python 3.10", "general")
    assert m.original_text == "Server A uses Python 3.10."          # original input preserved
    assert m.created_at and m.updated_at and m.valid_from == D(2025, 1, 15) and m.valid_until is None
    assert m.confidence == 0.85 and m.source.name == "User Input"


def test_memory_creation_structured(eng, session):
    r = eng.ingest_structured("Server X", "port", "8080", "production", confidence=0.7)
    m = session.get(Memory, r.memory_id)
    assert (m.attribute, m.context, m.confidence) == ("port", "production", 0.7)


@pytest.mark.parametrize("text,ent,attr,val,ctx", [
    ("Production server uses Python 3.12.", "Server", "programming_language", "Python 3.12", "production"),
    ("Project Alpha has a deadline of December 20.", "Project Alpha", "deadline", "December 20", "general"),
    ("Database backup frequency is daily.", "Database", "backup_frequency", "daily", "general"),
    ("Alice Chen was promoted to Senior Software Engineer.", "Alice Chen", "role", "Senior Software Engineer", "general"),
    ("Server B runs Ubuntu 24.04", "Server B", "operating_system", "Ubuntu 24.04", "general"),
])
def test_parser(text, ent, attr, val, ctx):
    p = parse_statement(text)
    assert (p.entity, p.attribute, p.value, p.context) == (ent, attr, val, ctx)


def test_parser_flags():
    assert parse_statement("Server A migrated to Python 3.12").is_update
    assert parse_statement("Correction: Project Alpha's deadline is December 22").is_correction
    assert parse_statement("Server C might be running PostgreSQL 17").hedged
    assert not parse_statement("Project X deadline is May 5").hedged          # "May" the month is not a hedge
    assert parse_statement("Project X deadline is May 5").value == "May 5"
    with pytest.raises(ParseError):
        parse_statement("hello world")


# 2. duplicate detection --------------------------------------------------------------
def test_duplicate_detection(eng, session):
    eng.ingest_text("Server B uses Ubuntu 24.04.")
    r = eng.ingest_text("Server B runs Ubuntu 24.04.")
    assert r.decision == "REJECT" and r.rule_id == "R1_DUPLICATE" and "Duplicate" in r.reason
    assert len(mems(session, entity_key="server b", status="ACTIVE")) == 1
    assert mems(session, status="REJECTED")[0].status_reason.startswith("Rejected")


def test_duplicate_from_independent_source_records_support(eng, session):
    eng.get_or_create_source("Monitor", "system_generated", "", 0.9, "VERIFIED")
    eng.ingest_text("Server B uses Ubuntu 24.04.")
    r = eng.ingest_text("Server B uses Ubuntu 24.04.", source="Monitor")
    assert r.decision == "REJECT" and ("SUPPORTS", r.memory_id, r.existing_ids[0]) in r.relationships


# 3. replacement ----------------------------------------------------------------------
def test_replacement(eng, session):
    a = eng.ingest_text("Server A uses Python 3.10.", valid_from=D(2025, 1, 15))
    b = eng.ingest_text("Server A migrated to Python 3.12.", valid_from=D(2025, 3, 10))
    old, new = session.get(Memory, a.memory_id), session.get(Memory, b.memory_id)
    assert b.decision == "REPLACE"
    assert old.status == "SUPERSEDED" and old.valid_until == D(2025, 3, 10) and old.value == "Python 3.10"  # preserved
    assert new.status == "ACTIVE"
    rel = session.scalar(select(MemoryRelationship).where(MemoryRelationship.rel_type == "SUPERSEDES"))
    assert (rel.from_memory_id, rel.to_memory_id) == (new.id, old.id)


def test_replacement_by_newer_explicit_date(eng, session):
    eng.ingest_text("Server N uses Python 3.10.", valid_from=D(2025, 1, 1))
    r = eng.ingest_text("Server N uses Python 3.12.", valid_from=D(2025, 3, 1))
    assert r.decision == "REPLACE" and r.rule_id == "R5B_NEWER_DATE"


# 4. modification ---------------------------------------------------------------------
def test_modification_preserves_previous_version(eng, session):
    a = eng.ingest_text("Project Alpha has a deadline of December 20.")
    r = eng.ingest_text("Correction: Project Alpha's deadline is December 22.")
    m = session.get(Memory, a.memory_id)
    assert r.decision == "MODIFY" and r.memory_id == a.memory_id
    assert m.value == "December 22" and m.status == "ACTIVE" and m.version == 2
    v = session.scalars(select(MemoryVersion).where(MemoryVersion.memory_id == m.id)).all()
    assert [x.value for x in v] == ["December 20"] and "MODIFY" in v[0].change_reason
    assert len(mems(session, entity_key="project alpha")) == 1
    ev = session.scalar(select(ConflictEvent))
    assert ev.conflict_type == "CORRECTION" and ev.resolution_status == "AUTO_RESOLVED"


def test_manual_edit_keeps_history(eng, session):
    r = eng.ingest_text("Server A uses Python 3.10.")
    eng.update_memory(r.memory_id, "typo fix", value="Python 3.11", context="Production")
    m = session.get(Memory, r.memory_id)
    assert m.value == "Python 3.11" and m.context == "production" and m.version == 2
    assert session.scalars(select(MemoryVersion)).first().value == "Python 3.10"
    with pytest.raises(ValueError):
        eng.update_memory(r.memory_id, confidence=3)
    with pytest.raises(ValueError):
        eng.update_memory(r.memory_id, status="ACTIVE")


def test_soft_delete(eng, session):
    r = eng.ingest_text("Server A uses Python 3.10.")
    eng.delete_memory(r.memory_id)
    m = session.get(Memory, r.memory_id)
    assert m.status == "DELETED" and session.scalars(select(MemoryVersion)).first() is not None


# 5. contextual coexistence -----------------------------------------------------------
def test_contextual_coexistence(eng, session):
    eng.ingest_text("Production server uses Python 3.12.")
    r = eng.ingest_text("Development server uses Python 3.10.")
    ms = mems(session, entity_key="server")
    assert r.decision == "COEXIST" and r.rule_id == "R2_CONTEXT"
    assert {m.context for m in ms} == {"production", "development"} and all(m.status == "ACTIVE" for m in ms)
    assert session.scalar(select(MemoryRelationship).where(MemoryRelationship.rel_type == "RELATED_TO"))


def test_nonoverlapping_periods_coexist(eng, session):
    eng.ingest_text("Server L uses Python 3.9.", valid_from=D(2024, 1, 1), valid_until=D(2024, 12, 31))
    r = eng.ingest_text("Server L uses Python 3.12.", valid_from=D(2025, 2, 1))
    assert r.decision == "COEXIST" and r.rule_id == "R3_TEMPORAL"


def test_backfill_older_fact_becomes_history(eng, session):
    eng.ingest_text("Server M uses Python 3.12.", valid_from=D(2025, 3, 1))
    r = eng.ingest_text("Server M uses Python 3.10.", valid_from=D(2025, 1, 1))
    m = session.get(Memory, r.memory_id)
    assert r.decision == "COEXIST" and r.rule_id == "R3B_BACKFILL"
    assert m.valid_until == D(2025, 3, 1) and m.status == "SUPERSEDED"


# 6. contradiction --------------------------------------------------------------------
def test_contradiction_detection(eng, session):
    a = eng.ingest_text("Database backup frequency is daily.")
    b = eng.ingest_text("Database backup frequency is weekly.")
    assert b.decision == "REVIEW_REQUIRED" and b.rule_id == "R6_CONTRADICTION"
    assert session.get(Memory, a.memory_id).status == "ACTIVE"
    assert session.get(Memory, b.memory_id).status == "PENDING_REVIEW"
    rel = session.scalar(select(MemoryRelationship).where(MemoryRelationship.rel_type == "CONTRADICTS"))
    assert (rel.from_memory_id, rel.to_memory_id) == (b.memory_id, a.memory_id)
    ev = session.scalar(select(ConflictEvent))
    assert ev.resolution_status == "OPEN" and ev.recommended_action and ev.explanation


def test_weak_source_update_goes_to_review(eng, session):
    eng.get_or_create_source("Weak", "user_input", "", 0.6, "UNVERIFIED")
    eng.get_or_create_source("Strong", "imported_json", "", 0.95, "VERIFIED")
    eng.ingest_text("Server O uses Python 3.12.", source="Strong", valid_from=D(2025, 1, 1))
    r = eng.ingest_text("Server O has migrated to Python 3.8.", source="Weak", valid_from=D(2025, 6, 1))
    assert r.decision == "REVIEW_REQUIRED" and r.rule_id == "R6B_WEAK_UPDATE"


# 7. rejection / invalid input --------------------------------------------------------
@pytest.mark.parametrize("kw", [
    dict(entity="", attribute="a", value="v"), dict(entity="E", attribute="", value="v"), dict(entity="E", attribute="a", value="  "),
    dict(entity="E", attribute="a", value="v", confidence=1.5), dict(entity="E", attribute="a", value="x" * 600),
    dict(entity="E", attribute="a", value="v", valid_from=D(2025, 5, 1), valid_until=D(2025, 1, 1)),
])
def test_invalid_input_rejected_and_logged(eng, session, kw):
    r = eng.ingest_structured(**kw)
    assert r.decision == "REJECT" and r.rule_id == "R0_VALIDATION" and r.memory_id is None
    assert session.scalar(select(func.count(Memory.id))) == 0
    log = session.scalar(select(DecisionLog))
    assert log.decision == "REJECT" and "Invalid input" in log.reason


def test_unparseable_text_rejected(eng, session):
    r = eng.ingest_text("blah blah")
    assert r.decision == "REJECT" and session.scalar(select(func.count(Memory.id))) == 0


# 8. human review ---------------------------------------------------------------------
def _contradiction(eng):
    a = eng.ingest_text("Database backup frequency is daily.")
    b = eng.ingest_text("Database backup frequency is weekly.")
    return a, b


def test_review_approve(eng, session):
    a, b = _contradiction(eng)
    eng.resolve_conflict(b.conflict_ids[0], "APPROVE", "confirmed by ops")
    old, new = session.get(Memory, a.memory_id), session.get(Memory, b.memory_id)
    assert new.status == "ACTIVE" and new.verification_status == "HUMAN_VERIFIED" and old.status == "SUPERSEDED"
    assert session.scalar(select(ConflictEvent)).resolution_status == "RESOLVED"
    assert not session.scalar(select(MemoryRelationship).where(MemoryRelationship.rel_type == "CONTRADICTS"))
    assert session.scalar(select(DecisionLog).where(DecisionLog.decided_by == "human"))


def test_review_reject(eng, session):
    a, b = _contradiction(eng)
    eng.resolve_conflict(b.conflict_ids[0], "REJECT")
    assert session.get(Memory, b.memory_id).status == "REJECTED" and session.get(Memory, a.memory_id).status == "ACTIVE"


def test_review_keep_both_and_double_resolution(eng, session):
    a, b = _contradiction(eng)
    eng.resolve_conflict(b.conflict_ids[0], "KEEP_BOTH")
    assert session.get(Memory, a.memory_id).status == session.get(Memory, b.memory_id).status == "ACTIVE"
    with pytest.raises(ValueError):
        eng.resolve_conflict(b.conflict_ids[0], "APPROVE")
    with pytest.raises(ValueError):
        eng.resolve_conflict(999, "NOPE")


# 12. confidence & low confidence -----------------------------------------------------
def test_low_confidence_not_established(eng, session):
    r = eng.ingest_text("Server C might be running PostgreSQL 17.")
    m = session.get(Memory, r.memory_id)
    assert r.decision == "REVIEW_REQUIRED" and r.rule_id == "R7_LOW_CONFIDENCE"
    assert m.status == "PENDING_REVIEW" and m.confidence == 0.42 and m.verification_status == "UNVERIFIED"


def test_low_confidence_approval_makes_it_human_verified(eng, session):
    r = eng.ingest_text("Server C might be running PostgreSQL 17.")
    eng.resolve_conflict(r.conflict_ids[0], "APPROVE")
    m = session.get(Memory, r.memory_id)
    assert m.status == "ACTIVE" and m.verification_status == "HUMAN_VERIFIED"


def test_confidence_formula_and_override(eng, session):
    eng.get_or_create_source("S", "user_input", "", 0.8, "UNVERIFIED")
    assert eng.ingest_text("Server Q uses Python 3.12.", source="S").confidence > 0
    assert session.get(Memory, 1).confidence == 0.8
    assert eng.ingest_structured("E", "a", "v", confidence=0.66).memory_id and session.get(Memory, 2).confidence == 0.66
    assert session.get(Memory, eng.ingest_text("Server Z probably uses Go 1.21.", source="S").memory_id).confidence == 0.4


# 11. provenance ----------------------------------------------------------------------
def test_provenance_tracking(eng, session):
    eng.get_or_create_source("Inf", "system_generated", "heuristic", 0.6, "INFERRED")
    r = eng.ingest_text("Server A uses Python 3.12.", source="Inf")
    m = session.get(Memory, r.memory_id)
    assert (m.source.name, m.source.source_type, m.source.description) == ("Inf", "system_generated", "heuristic")
    assert m.verification_status == "INFERRED"             # inferred info is never shown as verified
    assert m.original_text == "Server A uses Python 3.12." and m.created_at


def test_import_json_provenance(eng, session):
    res = eng.import_json([{"text": "Server D uses Python 3.12."}, {"entity": "Server D", "attribute": "port", "value": "22"},
                           {"entity": "", "attribute": "x", "value": "y"}, "junk", {"text": "x", "valid_from": "not-a-date"}],
                          "my.json", 0.9)
    assert [r.decision for r in res] == ["ADD", "ADD", "REJECT", "REJECT", "REJECT"]
    assert all(m.source.source_type == "imported_json" for m in session.scalars(select(Memory)))


# 13. dependency relationships --------------------------------------------------------
def test_relationships(eng, session):
    a = eng.ingest_text("Server A uses Python 3.12.").memory_id
    b = eng.ingest_text("Server B uses Ubuntu 24.04.").memory_id
    for t in ("DEPENDS_ON", "SUPPORTS", "RELATED_TO", "CONTRADICTS", "SUPERSEDES"):
        eng.add_relationship(a, b, t, "n")
    assert session.scalar(select(func.count(MemoryRelationship.id))) == 5
    with pytest.raises(ValueError):
        eng.add_relationship(a, b, "DEPENDS_ON")
    with pytest.raises(ValueError):
        eng.add_relationship(a, a, "DEPENDS_ON")
    with pytest.raises(ValueError):
        eng.add_relationship(a, b, "LOVES")
    with pytest.raises(ValueError):
        eng.add_relationship(a, 999, "DEPENDS_ON")


# database constraints ----------------------------------------------------------------
def test_database_constraints(eng, session):
    src = eng.get_or_create_source()
    base = dict(entity="E", entity_key="e", attribute="a", value="v", value_key="v", source_id=src.id, valid_from=D(2025, 1, 1))
    session.add(Memory(confidence=2.0, **base))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()
    session.add(Memory(confidence=0.5, **{**base, "source_id": 999}))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()
    session.add(Memory(confidence=0.5, status="BOGUS", **base))
    with pytest.raises(IntegrityError):
        session.commit()

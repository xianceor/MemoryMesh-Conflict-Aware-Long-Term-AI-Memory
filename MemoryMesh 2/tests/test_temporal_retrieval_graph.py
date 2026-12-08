from datetime import date

from sqlalchemy import select

import seed_data
from database import Memory, init_db, make_engine, make_session_factory
from graph_engine import build_nx, graph_stats, render_html
from memory_engine import MemoryEngine
from retrieval_engine import RetrievalEngine
from temporal_engine import is_valid_on, overlaps, refresh_statuses, temporal_state

D = date


def python_history(eng):
    eng.ingest_text("Server A uses Python 3.10.", valid_from=D(2025, 1, 15))
    eng.ingest_text("Server A migrated to Python 3.12.", valid_from=D(2025, 3, 10))


# 9/10. historical + current validity ----------------------------------------------------
def test_historical_and_current_validity(eng, session):
    python_history(eng)
    old, new = session.scalars(select(Memory).order_by(Memory.id)).all()
    assert is_valid_on(old, D(2025, 2, 15)) and not is_valid_on(new, D(2025, 2, 15))      # February -> 3.10
    assert is_valid_on(new, D(2025, 4, 15)) and not is_valid_on(old, D(2025, 4, 15))      # April -> 3.12
    assert is_valid_on(new, D(2026, 6, 1)) and temporal_state(new, D(2026, 6, 1)) == "CURRENT"
    assert temporal_state(old, D(2026, 6, 1)) == "HISTORICAL"
    assert not is_valid_on(old, D(2025, 3, 10))        # boundary: successor's start day belongs to the successor
    assert old.value == "Python 3.10"                  # never silently deleted


def test_overlap_arithmetic():
    assert overlaps(D(2025, 1, 1), None, D(2025, 6, 1), None)
    assert not overlaps(D(2025, 1, 1), D(2025, 3, 1), D(2025, 3, 1), None)
    assert not overlaps(D(2025, 1, 1), D(2025, 1, 1), D(2024, 1, 1), None)   # zero-length interval is empty


def test_future_dated_information(eng, session):
    eng.ingest_text("Server T uses Python 3.10.", valid_from=D(2025, 1, 1))
    r = eng.ingest_text("Server T upgraded to Python 3.13.", valid_from=D(2027, 1, 1))
    old, new = session.scalars(select(Memory).order_by(Memory.id)).all()
    assert new.status == "SCHEDULED" and old.status == "ACTIVE" and old.valid_until == D(2027, 1, 1)
    assert is_valid_on(old, D(2026, 6, 1)) and not is_valid_on(new, D(2026, 6, 1))
    assert temporal_state(new, D(2026, 6, 1)) == "FUTURE"
    refresh_statuses(session, D(2027, 2, 1))
    assert new.status == "ACTIVE" and old.status == "SUPERSEDED"


# 14. retrieval ---------------------------------------------------------------------------
def test_query_current_and_historical(eng, ret):
    python_history(eng)
    q = ret.ask("What programming language does Server A currently use?")
    assert q.answerable and "3.12" in q.answer and "3.10" not in q.answer
    assert "3.10" in ret.ask("What version did Server A use in February?").answer
    assert "3.12" in ret.ask("What version did Server A use in April?").answer
    assert "3.10" in ret.ask("What was Server A's programming language on 2025-02-01?").answer
    h = ret.ask("Show all historical information about Server A")
    assert "3.10" in h.answer and "3.12" in h.answer


def test_query_context_and_explanation(eng, ret):
    eng.ingest_text("Production server uses Python 3.12.")
    eng.ingest_text("Development server uses Python 3.10.")
    r = ret.ask("What programming language does the production server use?")
    assert "3.12" in r.answer and "3.10" not in r.answer
    assert r.explanation and r.results[0].reasons and r.results[0].score is not None


def test_query_contradictions_lowconf_source(eng, ret):
    eng.get_or_create_source("Runbook", "imported_json", "", 0.95, "VERIFIED")
    eng.ingest_text("Database backup frequency is daily.", source="Runbook")
    eng.ingest_text("Database backup frequency is weekly.")
    eng.ingest_text("Server C might be running PostgreSQL 17.")
    assert "weekly" in ret.ask("Which memories contradict each other?").answer
    assert "PostgreSQL 17" in ret.ask("Which memories have low confidence?").answer
    r = ret.ask("Which facts came from Runbook?")
    assert "daily" in r.answer and "weekly" not in r.answer


def test_query_refuses_to_fabricate(eng, ret):
    eng.ingest_text("Server C might be running PostgreSQL 17.")
    eng.ingest_text("Server A uses Python 3.12.")
    for q in ("What is the CEO's favourite colour?", "What database does Server Z use?", "What database does Server C use?",
              "What did Server A use in January 2019?"):
        r = ret.ask(q)
        assert not r.answerable and "cannot answer reliably" in r.answer, q


def test_query_empty_store_and_empty_question(ret):
    assert not ret.ask("anything?").answerable
    assert not ret.ask("   ").answerable


# 15. graph uses real database records ----------------------------------------------------
def test_graph_reflects_database(eng, session):
    python_history(eng)
    g = build_nx(session)
    st = graph_stats(g)
    assert st["memories"] == 2 and st["entities"] == 1 and st["by_type"]["SUPERSEDES"] == 1
    eng.ingest_text("Database backup frequency is daily.")
    eng.ingest_text("Database backup frequency is weekly.")
    st2 = graph_stats(build_nx(session))
    assert st2["memories"] == 4 and st2["by_type"]["CONTRADICTS"] == 1
    html = render_html(build_nx(session))
    assert "SUPERSEDES" in html and "CONTRADICTS" in html and "Python 3.12" in html


# seed data + scenarios -------------------------------------------------------------------
def test_seed_meets_requirements():
    e = make_engine(None)
    stats = seed_data.seed_database(e)
    assert stats["entities"] >= 10 and stats["memories"] >= 30 and stats["sources"] >= 5 and stats["relationships"] >= 10
    assert stats["open_conflicts"] >= 1
    with make_session_factory(e)() as s:
        confs = {m.confidence for m in s.scalars(select(Memory))}
        assert len(confs) >= 4                                            # multiple confidence levels
        assert any(m.status == "SUPERSEDED" for m in s.scalars(select(Memory)))
        assert RetrievalEngine(s).ask("What version did Server A use in January?").answerable
    assert seed_data.seed_if_empty(e) is False                           # does not reload non-empty DB


def test_seed_if_empty_loads_empty_db():
    e = make_engine(None)
    assert seed_data.seed_if_empty(e) is True


import pytest


@pytest.mark.parametrize("n", range(1, 7))
def test_demo_scenarios_run_real_engine(n, tmp_path, monkeypatch):
    monkeypatch.setattr(seed_data, "DATA_DIR", tmp_path)
    out = seed_data.run_scenario(n)
    assert out["all_passed"], out
    assert all(s["result"].reason for s in out["steps"])


def test_scenario_reset(tmp_path, monkeypatch):
    monkeypatch.setattr(seed_data, "DATA_DIR", tmp_path)
    seed_data.run_scenario(1)
    seed_data.reset_scenario(1)
    with make_session_factory(seed_data.sandbox_engine(1))() as s:
        assert s.scalar(select(Memory)) is None


# evaluation ------------------------------------------------------------------------------
def test_evaluation_reproducible_and_valid():
    import evaluation
    a, b = evaluation.run_all(), evaluation.run_all()
    assert a == b
    c = a["conflict_detection"]
    assert c["tp"] + c["fp"] + c["fn"] + c["tn"] == c["cases"]
    for k in ("precision", "recall", "f1", "decision_accuracy"):
        assert 0 <= c[k] <= 1
    assert a["retrieval"]["retrieval_accuracy"] >= 0.9 and a["retrieval"]["historical_query_accuracy"] >= 0.9

"""Sample dataset + demonstration scenarios.

Both are *executed through the real MemoryEngine*: the seed dataset is created by ingesting statements,
so every decision, relationship, conflict and history record in it was produced by the engine itself.
Scenarios run in isolated sandbox databases (data/sandbox_scenario_N.db) so they never touch the main data.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

from sqlalchemy import func, select

from database import (DATA_DIR, ConflictEvent, Memory, MemoryRelationship, MemoryVersion, Source, init_db,
                      make_engine, make_session_factory, reset_db)
from memory_engine import MemoryEngine
from retrieval_engine import RetrievalEngine

DEMO_SOURCE = "Demonstration Scenario"

SEED_SOURCES = [
    ("User Input", "user_input", "Facts typed into the Memory Explorer by a user.", 0.85, "UNVERIFIED"),
    (DEMO_SOURCE, "demonstration", "Statements injected by the Demonstration Lab.", 0.85, "UNVERIFIED"),
    ("Infrastructure Runbook", "imported_json", "Ops runbook exported as JSON; reviewed by the platform team.", 0.95, "VERIFIED"),
    ("HR Directory Export", "imported_json", "Employee directory export from the HR system.", 0.95, "VERIFIED"),
    ("Project Tracker", "imported_json", "Project tracker export (deadlines, owners, status).", 0.90, "VERIFIED"),
    ("Monitoring Agent", "system_generated", "Values observed directly by the monitoring agent.", 0.90, "VERIFIED"),
    ("Team Chat Hearsay", "user_input", "Unconfirmed statements overheard in team chat.", 0.45, "UNVERIFIED"),
    ("Inference Engine", "system_generated", "Values inferred by heuristics, not observed.", 0.60, "INFERRED"),
]


def _d(days_ago: int) -> date:
    return date.today() - timedelta(days=days_ago)


# (kind, payload...) -- chronological per entity so that updates follow originals
def _seed_steps():
    y = date.today().year - 1                       # Server A's history is anchored in a past year so that
    JAN, MAR, SEP = date(y, 1, 10), date(y, 3, 15), date(y, 9, 5)   # "in January / February / April" questions work
    RB, HR, PT, MON, HEAR, INF, USR = ("Infrastructure Runbook", "HR Directory Export", "Project Tracker",
                                       "Monitoring Agent", "Team Chat Hearsay", "Inference Engine", "User Input")
    S = lambda e, a, v, src, ago, ctx="general", upd=False, corr=False, text=None: dict(
        e=e, a=a, v=v, src=src, ago=ago, ctx=ctx, upd=upd, corr=corr, text=text)
    T = lambda text, src, ago: dict(text=text, src=src, ago=ago)
    return [
        # Server A: language + OS + memory, each with a historical update
        S("Server A", "programming_language", "Python 3.10", RB, JAN, text="Server A uses Python 3.10."),
        S("Server A", "programming_language", "Python 3.12", RB, MAR, upd=True, text="Server A migrated to Python 3.12."),
        S("Server A", "programming_language", "Python 3.12", MON, 10, text="Monitoring observed Server A running Python 3.12."),
        S("Server A", "operating_system", "Ubuntu 22.04", RB, JAN, text="Server A runs Ubuntu 22.04."),
        S("Server A", "operating_system", "Ubuntu 24.04", RB, SEP, upd=True, text="Server A upgraded to Ubuntu 24.04."),
        S("Server A", "memory_gb", "32 GB", MON, JAN, text="Monitoring: Server A has 32 GB RAM."),
        S("Server A", "memory_gb", "64 GB", MON, date(y, 11, 20), upd=True, text="Monitoring: Server A upgraded to 64 GB RAM."),
        # Server B
        S("Server B", "operating_system", "Ubuntu 24.04", RB, 150, text="Server B uses Ubuntu 24.04."),
        T("Server B runs Ubuntu 24.04.", USR, 5),                                   # duplicate -> REJECT
        S("Server B", "programming_language", "Java 17", RB, 200, text="Server B uses Java 17."),
        S("Server B", "programming_language", "Java 21", RB, 30, upd=True, text="Server B upgraded to Java 21."),
        # Server C (low-confidence rumour that conflicts with a verified fact)
        S("Server C", "database", "PostgreSQL 16", RB, 100, text="Server C uses PostgreSQL 16."),
        T("Server C might be running PostgreSQL 17.", HEAR, 3),
        # Context-dependent facts: generic "Server" in different environments
        S("Server", "programming_language", "Python 3.12", RB, 100, ctx="production", text="Production server uses Python 3.12."),
        S("Server", "programming_language", "Python 3.10", USR, 100, ctx="development", text="Development server uses Python 3.10."),
        S("Server", "programming_language", "Python 3.11", USR, 80, ctx="staging", text="Staging server uses Python 3.11."),
        # Database
        S("Database", "engine", "PostgreSQL 15", MON, 220, ctx="production", text="Production database engine is PostgreSQL 15."),
        S("Database", "engine", "PostgreSQL 16", MON, 100, ctx="production", upd=True, text="Production database upgraded to PostgreSQL 16."),
        S("Database", "backup_frequency", "daily", RB, 200, ctx="production", text="Database backup frequency is daily."),
        S("Database", "backup_frequency", "weekly", USR, 10, ctx="production", text="Database backup frequency is weekly."),  # contradiction
        S("Database", "retention_days", "30", RB, 200, text="Database retention is 30 days."),
        S("Database", "retention_days", "35", RB, 20, corr=True, text="Correction: Database retention is 35 days."),  # MODIFY
        # Projects
        T("Project Alpha has a deadline of December 20.", PT, 90),
        T("Correction: Project Alpha's deadline is December 22.", PT, 20),            # MODIFY
        S("Project Alpha", "status", "In progress", PT, 60, text="Project Alpha status is In progress."),
        S("Project Alpha", "owner", "Alice Chen", PT, 90, text="Project Alpha owner is Alice Chen."),
        T("Project Beta has a deadline of March 15.", PT, 70),
        T("Project Beta's deadline is April 30.", USR, 7),                            # contradiction -> REVIEW
        S("Project Beta", "status", "Planning", PT, 70, text="Project Beta status is Planning."),
        # People
        T("Alice Chen is a Software Engineer.", HR, 400),
        T("Alice Chen was promoted to Senior Software Engineer.", HR, 90),
        S("Alice Chen", "team", "Platform", HR, 400, text="Alice Chen team is Platform."),
        T("Bob Rao is a DevOps Engineer.", HR, 500),
        T("Bob Rao is a Site Reliability Engineer.", INF, 14),                        # lower-trust contradiction
        # Infrastructure services
        S("Load Balancer", "web_server", "Nginx 1.24", MON, 150, text="Load Balancer runs Nginx 1.24."),
        S("Payment Service", "programming_language", "Go 1.21", RB, 250, text="Payment Service uses Go 1.21."),
        S("Payment Service", "programming_language", "Go 1.23", RB, -20, upd=True, text="Payment Service will migrate to Go 1.23."),  # future-dated
        S("Auth Service", "database", "Redis 7.0", MON, 180, text="Auth Service uses Redis 7.0."),
    ]


def _find(s, entity: str, attribute: str, context: Optional[str] = None) -> Optional[Memory]:
    q = select(Memory).where(Memory.entity_key == entity.lower(), Memory.attribute == attribute,
                             Memory.status.in_(("ACTIVE", "SCHEDULED", "PENDING_REVIEW")))
    if context:
        q = q.where(Memory.context == context)
    return s.scalars(q.order_by(Memory.valid_from.desc())).first()


def seed_database(engine, reset: bool = True) -> dict:
    """(Re)build the sample dataset by running statements through the real engine."""
    if reset:
        reset_db(engine)
    else:
        init_db(engine)
    Session = make_session_factory(engine)
    with Session() as s:
        eng = MemoryEngine(s)
        for name, typ, desc, rel, ver in SEED_SOURCES:
            eng.get_or_create_source(name, typ, desc, rel, ver)
        for st in _seed_steps():
            vf = st["ago"] if isinstance(st["ago"], date) else _d(st["ago"])
            if "text" in st and "e" not in st:
                eng.ingest_text(st["text"], st["src"], valid_from=vf)
            else:
                eng.ingest_structured(st["e"], st["a"], st["v"], st["ctx"], st["src"], st["text"], None, vf, None,
                                      st["upd"], st["corr"])
        # explicit dependency / relatedness links between current facts
        links = [
            (("Payment Service", "programming_language"), ("Database", "engine", "production"), "DEPENDS_ON", "payments read/write the DB"),
            (("Auth Service", "database"), ("Database", "engine", "production"), "DEPENDS_ON", "sessions live next to the primary DB"),
            (("Load Balancer", "web_server"), ("Server B", "operating_system"), "DEPENDS_ON", "LB package built for this OS"),
            (("Project Alpha", "status"), ("Server A", "programming_language"), "DEPENDS_ON", "delivery needs the Python 3.12 stack"),
            (("Project Alpha", "owner"), ("Alice Chen", "team"), "RELATED_TO", "owner's team"),
        ]
        for a, b, typ, note in links:
            ma, mb = _find(s, *a), _find(s, *b)
            if ma and mb:
                eng.add_relationship(ma.id, mb.id, typ, note)
        stats = seed_stats(s)
    return stats


def seed_stats(s) -> dict:
    return {"entities": s.scalar(select(func.count(func.distinct(Memory.entity_key)))) or 0,
            "memories": s.scalar(select(func.count(Memory.id))) or 0,
            "sources": s.scalar(select(func.count(Source.id))) or 0,
            "relationships": s.scalar(select(func.count(MemoryRelationship.id))) or 0,
            "open_conflicts": s.scalar(select(func.count(ConflictEvent.id)).where(ConflictEvent.resolution_status == "OPEN")) or 0}


def seed_if_empty(engine) -> bool:
    init_db(engine)
    Session = make_session_factory(engine)
    with Session() as s:
        empty = (s.scalar(select(func.count(Memory.id))) or 0) == 0
    if empty:
        seed_database(engine, reset=False)
    return empty


# ===================================================================================== scenarios
def scenarios() -> list[dict]:
    y = date.today().year - 1          # dated in the past so "January/February/April" queries are unambiguous
    return [
        dict(id=1, title="Version update",
             description="A server is migrated to a newer Python. The old fact must become history; the new one becomes current.",
             steps=[dict(text="Server A uses Python 3.10.", valid_from=date(y, 1, 15), expect="ADD", when=f"January ({date(y,1,15)})"),
                    dict(text="Server A migrated to Python 3.12.", valid_from=date(y, 3, 10), expect="REPLACE", when=f"March ({date(y,3,10)})")],
             queries=[("What programming language did Server A use in February?", "3.10", "3.12"),
                      ("What programming language did Server A use in April?", "3.12", "3.10"),
                      ("What programming language does Server A currently use?", "3.12", "3.10")]),
        dict(id=2, title="Contextual coexistence",
             description="Two different environments legitimately use different versions. Neither should override the other.",
             steps=[dict(text="Production server uses Python 3.12.", expect="ADD", when="today"),
                    dict(text="Development server uses Python 3.10.", expect="COEXIST", when="today")],
             queries=[("What programming language does the production server use?", "3.12", "3.10"),
                      ("What programming language does the development server use?", "3.10", "3.12")]),
        dict(id=3, title="Contradictory information",
             description="Same entity, same context, overlapping validity, no evidence of an update: the engine must not guess.",
             steps=[dict(text="Database backup frequency is daily.", expect="ADD", when="today"),
                    dict(text="Database backup frequency is weekly.", expect="REVIEW_REQUIRED", when="today")],
             queries=[("Which memories contradict each other?", "weekly", None),
                      ("What is the backup frequency of the database?", "daily", "weekly")]),
        dict(id=4, title="Duplicate detection",
             description="The same fact phrased differently ('uses' vs 'runs') must not create a second active memory.",
             steps=[dict(text="Server B uses Ubuntu 24.04.", expect="ADD", when="today"),
                    dict(text="Server B runs Ubuntu 24.04.", expect="REJECT", when="today")],
             queries=[("What operating system does Server B use?", "Ubuntu 24.04", None)]),
        dict(id=5, title="Low confidence",
             description="A hedged claim ('might be') gets a reduced confidence and must not become an established fact.",
             steps=[dict(text="Server C might be running PostgreSQL 17.", expect="REVIEW_REQUIRED", when="today")],
             queries=[("What database does Server C use?", "cannot answer reliably", None),
                      ("Which memories have low confidence?", "PostgreSQL 17", None)]),
        dict(id=6, title="Memory modification",
             description="An explicit correction updates the existing memory; the previous value stays in version history.",
             steps=[dict(text="Project Alpha has a deadline of December 20.", expect="ADD", when="today"),
                    dict(text="Correction: Project Alpha's deadline is December 22.", expect="MODIFY", when="today")],
             queries=[("What is the deadline of Project Alpha?", "December 22", "December 20")]),
    ]


def _assertions(n: int, s) -> list[tuple[str, bool]]:
    mem = lambda **kw: s.scalars(select(Memory).filter_by(**kw)).all()
    rel = lambda t: s.scalar(select(func.count(MemoryRelationship.id)).where(MemoryRelationship.rel_type == t)) or 0
    if n == 1:
        old, new = mem(value="Python 3.10"), mem(value="Python 3.12")
        return [("Python 3.10 is historical (SUPERSEDED)", bool(old) and old[0].status == "SUPERSEDED"),
                ("Python 3.12 is ACTIVE", bool(new) and new[0].status == "ACTIVE"),
                ("A SUPERSEDES relationship exists", rel("SUPERSEDES") == 1)]
    if n == 2:
        ms = mem(attribute="programming_language")
        return [("Both memories are ACTIVE", len(ms) == 2 and all(m.status == "ACTIVE" for m in ms)),
                ("Contexts preserved (production / development)", {m.context for m in ms} == {"production", "development"})]
    if n == 3:
        ms = mem(attribute="backup_frequency")
        st = {m.value: m.status for m in ms}
        return [("'daily' stays ACTIVE", st.get("daily") == "ACTIVE"),
                ("'weekly' is PENDING_REVIEW (not an established fact)", st.get("weekly") == "PENDING_REVIEW"),
                ("A CONTRADICTS relationship exists", rel("CONTRADICTS") == 1),
                ("An OPEN conflict awaits human resolution or was resolved by a human",
                 (s.scalar(select(func.count(ConflictEvent.id))) or 0) >= 1)]
    if n == 4:
        ms = mem(attribute="operating_system")
        return [("Exactly one ACTIVE memory for Server B's OS", sum(m.status == "ACTIVE" for m in ms) == 1),
                ("The duplicate is stored only as REJECTED audit record", sum(m.status == "REJECTED" for m in ms) == 1)]
    if n == 5:
        ms = mem(entity_key="server c")
        m = ms[0] if ms else None
        return [("Memory is PENDING_REVIEW (not ACTIVE)", bool(m) and m.status == "PENDING_REVIEW"),
                ("Confidence is below the 0.50 threshold", bool(m) and m.confidence < 0.5),
                ("Verification status is UNVERIFIED", bool(m) and m.verification_status == "UNVERIFIED")]
    if n == 6:
        ms = mem(entity_key="project alpha", attribute="deadline")
        m = ms[0] if ms else None
        vers = s.scalars(select(MemoryVersion).where(MemoryVersion.memory_id == m.id)).all() if m else []
        return [("Current value is 'December 22' and ACTIVE", bool(m) and m.value == "December 22" and m.status == "ACTIVE"),
                ("Previous value 'December 20' preserved in version history", any(v.value == "December 20" for v in vers)),
                ("Only one deadline memory exists (modified in place)", len(ms) == 1)]
    return []


def sandbox_engine(n: int):
    return make_engine(DATA_DIR / f"sandbox_scenario_{n}.db")


def reset_scenario(n: int) -> None:
    eng = sandbox_engine(n)
    reset_db(eng)
    eng.dispose()


def run_scenario(n: int) -> dict:
    """Reset the scenario's sandbox DB, run every step through the real engine, then evaluate checks."""
    sc = next(x for x in scenarios() if x["id"] == n)
    eng = sandbox_engine(n)
    reset_db(eng)
    Session = make_session_factory(eng)
    out = {"scenario": sc, "steps": [], "queries": [], "assertions": []}
    with Session() as s:
        me = MemoryEngine(s)
        me.get_or_create_source(DEMO_SOURCE, "demonstration", "Statements injected by the Demonstration Lab.", 0.85, "UNVERIFIED")
        for st in sc["steps"]:
            r = me.ingest_text(st["text"], DEMO_SOURCE, valid_from=st.get("valid_from"))
            out["steps"].append({"input": st["text"], "when": st["when"], "expected": st["expect"], "result": r,
                                 "match": r.decision == st["expect"]})
        re_ = RetrievalEngine(s)
        for q, must, must_not in sc["queries"]:
            qr = re_.ask(q)
            ok = must.lower() in qr.answer.lower() and (must_not is None or must_not.lower() not in qr.answer.lower())
            out["queries"].append({"question": q, "answer": qr.answer, "ok": ok, "must": must, "must_not": must_not})
        out["assertions"] = [{"check": c, "ok": ok} for c, ok in _assertions(n, s)]
    out["all_passed"] = all(x["match"] for x in out["steps"]) and all(x["ok"] for x in out["queries"]) \
        and all(x["ok"] for x in out["assertions"])
    eng.dispose()
    return out

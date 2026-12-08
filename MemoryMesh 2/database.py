"""MemoryMesh database layer (SQLite + SQLAlchemy).

Tables: memories, sources, memory_relationships, conflict_events, decision_logs,
plus memory_versions (preserves the previous state of a memory whenever it is MODIFIED).
The schema is created automatically by `init_db`.
"""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Optional

from sqlalchemy import (CheckConstraint, Date, DateTime, Float, ForeignKey, Index, Integer,
                        String, Text, UniqueConstraint, create_engine, event)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker
from sqlalchemy.pool import StaticPool

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_DB_PATH = DATA_DIR / "memorymesh.db"

# ---- controlled vocabularies -------------------------------------------------------------
STATUSES = ("ACTIVE", "SUPERSEDED", "EXPIRED", "SCHEDULED", "PENDING_REVIEW", "REJECTED", "DELETED")
HISTORICAL_STATUSES = ("SUPERSEDED", "EXPIRED")
# statuses whose content may be used to answer "what was/is true" questions
TRUSTED_STATUSES = ("ACTIVE", "SUPERSEDED", "EXPIRED", "SCHEDULED")
SOURCE_TYPES = ("user_input", "demonstration", "imported_json", "system_generated")
VERIFICATION = ("VERIFIED", "UNVERIFIED", "INFERRED", "HUMAN_VERIFIED")
REL_TYPES = ("SUPERSEDES", "CONTRADICTS", "SUPPORTS", "DEPENDS_ON", "RELATED_TO")
DECISIONS = ("ADD", "REPLACE", "MODIFY", "COEXIST", "REJECT", "REVIEW_REQUIRED")


class Base(DeclarativeBase):
    pass


class Source(Base):
    __tablename__ = "sources"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    source_type: Mapped[str] = mapped_column(String(30), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="")
    reliability: Mapped[float] = mapped_column(Float, nullable=False, default=0.8)
    verification_status: Mapped[str] = mapped_column(String(20), nullable=False, default="UNVERIFIED")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    memories = relationship("Memory", back_populates="source")
    __table_args__ = (
        CheckConstraint("reliability >= 0 AND reliability <= 1", name="ck_source_reliability"),
        CheckConstraint("source_type IN ('user_input','demonstration','imported_json','system_generated')",
                        name="ck_source_type"),
        CheckConstraint("verification_status IN ('VERIFIED','UNVERIFIED','INFERRED','HUMAN_VERIFIED')",
                        name="ck_source_verification"),
    )


class Memory(Base):
    __tablename__ = "memories"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    entity: Mapped[str] = mapped_column(String(200), nullable=False)
    entity_key: Mapped[str] = mapped_column(String(200), nullable=False)
    attribute: Mapped[str] = mapped_column(String(100), nullable=False)
    value: Mapped[str] = mapped_column(String(500), nullable=False)
    value_key: Mapped[str] = mapped_column(String(500), nullable=False)
    context: Mapped[str] = mapped_column(String(100), nullable=False, default="general")
    original_text: Mapped[str] = mapped_column(Text, default="")
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    verification_status: Mapped[str] = mapped_column(String(20), nullable=False, default="UNVERIFIED")
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="ACTIVE")
    status_reason: Mapped[str] = mapped_column(Text, default="")
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)  # ingestion timestamp
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    valid_from: Mapped[date] = mapped_column(Date, nullable=False)
    valid_until: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    source = relationship("Source", back_populates="memories")
    versions = relationship("MemoryVersion", back_populates="memory", order_by="MemoryVersion.version")
    __table_args__ = (
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_mem_confidence"),
        CheckConstraint("valid_until IS NULL OR valid_until >= valid_from", name="ck_mem_validity_order"),
        CheckConstraint("length(trim(entity)) > 0 AND length(trim(attribute)) > 0 AND length(trim(value)) > 0",
                        name="ck_mem_nonempty"),
        CheckConstraint("status IN ('ACTIVE','SUPERSEDED','EXPIRED','SCHEDULED','PENDING_REVIEW','REJECTED','DELETED')",
                        name="ck_mem_status"),
        Index("ix_mem_entity_attr", "entity_key", "attribute"),
        Index("ix_mem_status", "status"),
        Index("ix_mem_source", "source_id"),
        Index("ix_mem_context", "context"),
    )


class MemoryVersion(Base):
    """Snapshot of a memory *before* it was modified (history of MODIFY operations)."""
    __tablename__ = "memory_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    memory_id: Mapped[int] = mapped_column(ForeignKey("memories.id"), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    entity: Mapped[str] = mapped_column(String(200))
    attribute: Mapped[str] = mapped_column(String(100))
    value: Mapped[str] = mapped_column(String(500))
    context: Mapped[str] = mapped_column(String(100))
    confidence: Mapped[float] = mapped_column(Float)
    valid_from: Mapped[date] = mapped_column(Date)
    valid_until: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    status: Mapped[str] = mapped_column(String(20))
    source_id: Mapped[int] = mapped_column(Integer)
    original_text: Mapped[str] = mapped_column(Text, default="")
    changed_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    change_reason: Mapped[str] = mapped_column(Text, default="")
    memory = relationship("Memory", back_populates="versions")
    __table_args__ = (Index("ix_ver_memory", "memory_id"),)


class MemoryRelationship(Base):
    __tablename__ = "memory_relationships"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    from_memory_id: Mapped[int] = mapped_column(ForeignKey("memories.id"), nullable=False)
    to_memory_id: Mapped[int] = mapped_column(ForeignKey("memories.id"), nullable=False)
    rel_type: Mapped[str] = mapped_column(String(20), nullable=False)
    note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    from_memory = relationship("Memory", foreign_keys=[from_memory_id])
    to_memory = relationship("Memory", foreign_keys=[to_memory_id])
    __table_args__ = (
        UniqueConstraint("from_memory_id", "to_memory_id", "rel_type", name="uq_rel"),
        CheckConstraint("rel_type IN ('SUPERSEDES','CONTRADICTS','SUPPORTS','DEPENDS_ON','RELATED_TO')",
                        name="ck_rel_type"),
        CheckConstraint("from_memory_id != to_memory_id", name="ck_rel_not_self"),
        Index("ix_rel_from", "from_memory_id"),
        Index("ix_rel_to", "to_memory_id"),
    )


class ConflictEvent(Base):
    __tablename__ = "conflict_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    incoming_memory_id: Mapped[Optional[int]] = mapped_column(ForeignKey("memories.id"), nullable=True)
    incoming_text: Mapped[str] = mapped_column(Text, default="")
    existing_memory_id: Mapped[Optional[int]] = mapped_column(ForeignKey("memories.id"), nullable=True)
    conflict_type: Mapped[str] = mapped_column(String(30), nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    recommended_action: Mapped[str] = mapped_column(String(300), nullable=False)
    resolution_status: Mapped[str] = mapped_column(String(20), nullable=False, default="OPEN")
    resolution_note: Mapped[str] = mapped_column(Text, default="")
    detected_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    incoming = relationship("Memory", foreign_keys=[incoming_memory_id])
    existing = relationship("Memory", foreign_keys=[existing_memory_id])
    __table_args__ = (
        CheckConstraint("resolution_status IN ('OPEN','RESOLVED','AUTO_RESOLVED')", name="ck_conf_status"),
        Index("ix_conf_status", "resolution_status"),
        Index("ix_conf_incoming", "incoming_memory_id"),
    )


class DecisionLog(Base):
    __tablename__ = "decision_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    incoming_memory_id: Mapped[Optional[int]] = mapped_column(ForeignKey("memories.id"), nullable=True)
    existing_memory_id: Mapped[Optional[int]] = mapped_column(ForeignKey("memories.id"), nullable=True)
    incoming_text: Mapped[str] = mapped_column(Text, default="")
    decision: Mapped[str] = mapped_column(String(20), nullable=False)
    rule_id: Mapped[str] = mapped_column(String(30), default="")
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    source_id: Mapped[Optional[int]] = mapped_column(ForeignKey("sources.id"), nullable=True)
    decided_by: Mapped[str] = mapped_column(String(10), nullable=False, default="engine")
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    incoming = relationship("Memory", foreign_keys=[incoming_memory_id])
    existing = relationship("Memory", foreign_keys=[existing_memory_id])
    __table_args__ = (
        CheckConstraint("decision IN ('ADD','REPLACE','MODIFY','COEXIST','REJECT','REVIEW_REQUIRED')",
                        name="ck_dec_type"),
        Index("ix_dec_time", "timestamp"),
        Index("ix_dec_decision", "decision"),
    )


# ---- engine / session helpers ------------------------------------------------------------
def make_engine(path=None):
    """File-backed SQLite engine; `path=None` gives a private in-memory database (tests)."""
    if path is None:
        eng = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    else:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        eng = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})

    @event.listens_for(eng, "connect")
    def _fk_on(dbapi_conn, _):  # enforce foreign keys in SQLite
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    return eng


def init_db(engine) -> None:
    Base.metadata.create_all(engine)


def reset_db(engine) -> None:
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


def make_session_factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False)

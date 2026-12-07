"""SQLite persistence for MemoryMesh. The database is created on first use."""
from pathlib import Path
from sqlalchemy import (create_engine, String, Text, Float, DateTime, ForeignKey,
                        Index, CheckConstraint, event, inspect)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from datetime import datetime, timezone
import os

DB_PATH = Path(os.environ.get("MEMORYMESH_DB", Path(__file__).with_name("memorymesh.db")))
engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
@event.listens_for(engine, "connect")
def _fk_on(dbapi_connection, _):
    dbapi_connection.execute("PRAGMA foreign_keys=ON")
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
class Base(DeclarativeBase): pass
def now(): return datetime.now(timezone.utc).replace(tzinfo=None)

class Source(Base):
    __tablename__ = "sources"
    __table_args__ = (
        CheckConstraint("source_type IN ('user_input','demonstration','imported_json','system_generated')", name="ck_source_type"),
        CheckConstraint("verification_status IN ('verified','unverified','reviewed')", name="ck_source_verification"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    source_type: Mapped[str] = mapped_column(String(40), default="user_input")
    description: Mapped[str] = mapped_column(String(300), default="User supplied information")
    verification_status: Mapped[str] = mapped_column(String(30), default="unverified")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)

class Memory(Base):
    __tablename__ = "memories"
    __table_args__ = (
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_memory_confidence"),
        CheckConstraint("valid_until IS NULL OR valid_until > valid_from", name="ck_memory_validity"),
        CheckConstraint("status IN ('active','superseded','modified','rejected','deleted')", name="ck_memory_status"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    entity: Mapped[str] = mapped_column(String(200), index=True)
    attribute: Mapped[str] = mapped_column(String(200), index=True)
    value: Mapped[str] = mapped_column(Text)
    context: Mapped[str] = mapped_column(String(300), default="general")
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), index=True)
    original_input: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float, default=.7)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    valid_from: Mapped[datetime] = mapped_column(DateTime, default=now, index=True)
    valid_until: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(30), default="active", index=True)
    version_of: Mapped[int | None] = mapped_column(ForeignKey("memories.id"), nullable=True)
    review_required: Mapped[bool] = mapped_column(default=False)
Index("ix_memory_lookup", Memory.entity, Memory.attribute, Memory.status)

class Relationship(Base):
    __tablename__ = "memory_relationships"
    __table_args__ = (
        CheckConstraint("relation_type IN ('SUPERSEDES','CONTRADICTS','SUPPORTS','DEPENDS_ON','RELATED_TO')", name="ck_relationship_type"),
        CheckConstraint("from_memory_id != to_memory_id", name="ck_relationship_not_self"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    from_memory_id: Mapped[int] = mapped_column(ForeignKey("memories.id"), index=True)
    to_memory_id: Mapped[int] = mapped_column(ForeignKey("memories.id"), index=True)
    relation_type: Mapped[str] = mapped_column(String(30), index=True)
    explanation: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)

class ConflictEvent(Base):
    __tablename__ = "conflict_events"
    __table_args__ = (CheckConstraint("resolution_status IN ('pending','approve','reject','resolve')", name="ck_conflict_resolution"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    incoming_memory_id: Mapped[int] = mapped_column(ForeignKey("memories.id"), index=True)
    existing_memory_id: Mapped[int | None] = mapped_column(ForeignKey("memories.id"), nullable=True)
    conflict_type: Mapped[str] = mapped_column(String(40))
    explanation: Mapped[str] = mapped_column(Text)
    resolution_status: Mapped[str] = mapped_column(String(30), default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)

class DecisionLog(Base):
    __tablename__ = "decision_logs"
    __table_args__ = (CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_decision_confidence"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    incoming_memory_id: Mapped[int | None] = mapped_column(ForeignKey("memories.id"), nullable=True)
    compared_memory_id: Mapped[int | None] = mapped_column(ForeignKey("memories.id"), nullable=True)
    incoming_snapshot: Mapped[str | None] = mapped_column(Text, nullable=True)
    outcome: Mapped[str] = mapped_column(String(40), index=True)
    reason: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float)
    source_id: Mapped[int | None] = mapped_column(ForeignKey("sources.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)

def init_db():
    Base.metadata.create_all(engine)
    # Apply additive, data-preserving SQLite upgrades for existing local installs.
    columns={column["name"] for column in inspect(engine).get_columns("decision_logs")}
    if "incoming_snapshot" not in columns:
        with engine.begin() as connection:
            connection.exec_driver_sql("ALTER TABLE decision_logs ADD COLUMN incoming_snapshot TEXT")

"""Temporal reasoning (deterministic date arithmetic, no ML).

Validity interval convention: a memory is valid on day d when  valid_from <= d < valid_until
(valid_until = None means open-ended). A replaced fact therefore stops being valid on the
day its successor becomes valid.
"""
from __future__ import annotations

import calendar
from datetime import date
from typing import Iterable, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from database import TRUSTED_STATUSES, Memory, MemoryRelationship


def overlaps(a_from: date, a_until: Optional[date], b_from: date, b_until: Optional[date]) -> bool:
    """Do the half-open intervals [a_from, a_until) and [b_from, b_until) share any day?
    A zero-length interval (from == until) is empty and never overlaps."""
    if a_until is not None and a_until <= a_from:
        return False
    if b_until is not None and b_until <= b_from:
        return False
    a_end_ok = a_until is None or b_from < a_until
    b_end_ok = b_until is None or a_from < b_until
    return a_end_ok and b_end_ok


def is_valid_on(m: Memory, day: date) -> bool:
    if m.status not in TRUSTED_STATUSES:
        return False
    return m.valid_from <= day and (m.valid_until is None or day < m.valid_until)


def is_valid_during(m: Memory, start: date, end_inclusive: date) -> bool:
    if m.status not in TRUSTED_STATUSES:
        return False
    return overlaps(m.valid_from, m.valid_until, start, end_inclusive.fromordinal(end_inclusive.toordinal() + 1))


def temporal_state(m: Memory, today: Optional[date] = None) -> str:
    """CURRENT / HISTORICAL / FUTURE / NOT_ESTABLISHED, computed from dates (not just the stored status)."""
    today = today or date.today()
    if m.status in ("PENDING_REVIEW", "REJECTED", "DELETED"):
        return "NOT_ESTABLISHED"
    if m.valid_from > today:
        return "FUTURE"
    if m.valid_until is not None and m.valid_until <= today:
        return "HISTORICAL"
    return "CURRENT"


def month_window(year: int, month: int) -> tuple[date, date]:
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def refresh_statuses(session: Session, today: Optional[date] = None) -> int:
    """Roll stored statuses forward with the calendar:
    SCHEDULED -> ACTIVE once valid_from has arrived; ACTIVE -> SUPERSEDED (if a SUPERSEDES relationship points at it) or EXPIRED once
    valid_until has passed. (Replacements that are already effective are marked SUPERSEDED immediately.)"""
    today = today or date.today()
    changed = 0
    for m in session.scalars(select(Memory).where(Memory.status.in_(("SCHEDULED", "ACTIVE")))):
        if m.status == "SCHEDULED" and m.valid_from <= today:
            m.status, changed = "ACTIVE", changed + 1
        if m.status == "ACTIVE" and m.valid_until is not None and m.valid_until <= today:
            replaced = session.scalar(select(MemoryRelationship.id).where(
                MemoryRelationship.to_memory_id == m.id, MemoryRelationship.rel_type == "SUPERSEDES"))
            m.status, changed = ("SUPERSEDED" if replaced else "EXPIRED"), changed + 1
            m.status_reason = f"Validity ended on {m.valid_until.isoformat()}"
    if changed:
        session.commit()
    return changed


def valid_memories(memories: Iterable[Memory], day: Optional[date] = None,
                   window: Optional[tuple[date, date]] = None) -> list[Memory]:
    if window:
        return [m for m in memories if is_valid_during(m, *window)]
    return [m for m in memories if is_valid_on(m, day or date.today())]


def timeline(session: Session, entity_key: str, attribute: Optional[str] = None) -> list[Memory]:
    q = select(Memory).where(Memory.entity_key == entity_key, Memory.status.in_(TRUSTED_STATUSES))
    if attribute:
        q = q.where(Memory.attribute == attribute)
    return sorted(session.scalars(q), key=lambda m: (m.attribute, m.context, m.valid_from))

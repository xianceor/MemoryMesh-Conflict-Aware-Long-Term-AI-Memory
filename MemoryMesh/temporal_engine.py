from datetime import datetime
from sqlalchemy import select, or_
from database import Memory, now

def at_date(session, entity, attribute=None, when=None, context=None):
    when = when or now()
    q = select(Memory).where(Memory.entity.ilike(entity), Memory.valid_from <= when,
        or_(Memory.valid_until.is_(None), Memory.valid_until > when),
        Memory.status.notin_(["rejected", "deleted"]))
    if attribute: q = q.where(Memory.attribute.ilike(attribute))
    if context: q = q.where(Memory.context.ilike(context))
    return list(session.scalars(q.order_by(Memory.valid_from.desc())))

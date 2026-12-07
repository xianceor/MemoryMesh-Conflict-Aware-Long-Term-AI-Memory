"""Explainable deterministic memory decisions; no LLM or external services."""
import json
import re
from datetime import datetime, timedelta
from sqlalchemy import select
from database import (Memory, Source, Relationship, ConflictEvent, DecisionLog, now)

OUTCOMES = ("REPLACE", "MODIFY", "COEXIST", "REJECT", "REVIEW_REQUIRED")
SOURCE_TYPES={"user_input","demonstration","imported_json","system_generated"}
VERIFICATION_STATES={"verified","unverified","reviewed"}
def normalized(s): return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()
def create_source(session, source_type="user_input", description="User supplied information", verification_status="unverified"):
    if source_type not in SOURCE_TYPES: raise ValueError(f"source_type must be one of {', '.join(sorted(SOURCE_TYPES))}")
    if verification_status not in VERIFICATION_STATES: raise ValueError("verification_status must be verified, unverified, or reviewed")
    row=Source(source_type=source_type,description=description,verification_status=verification_status); session.add(row); session.flush(); return row
def _log(session, outcome, reason, confidence, incoming=None, compared=None, source_id=None, incoming_snapshot=None):
    if incoming is not None and incoming_snapshot is None:
        incoming_snapshot=json.dumps({"entity":incoming.entity,"attribute":incoming.attribute,"value":incoming.value,"context":incoming.context,"valid_from":incoming.valid_from.isoformat(),"valid_until":incoming.valid_until.isoformat() if incoming.valid_until else None,"confidence":incoming.confidence,"original_input":incoming.original_input},ensure_ascii=False)
    session.add(DecisionLog(outcome=outcome,reason=reason,confidence=confidence,
        incoming_memory_id=getattr(incoming,"id",None),compared_memory_id=getattr(compared,"id",None),source_id=source_id,incoming_snapshot=incoming_snapshot))
def add_memory(session, entity, attribute, value, context="general", source=None, confidence=.7,
               valid_from=None, valid_until=None, original_input=None, force_update=False, modify_memory_id=None):
    entity=(entity or "").strip(); attribute=(attribute or "").strip(); value=(value or "").strip(); context=(context or "general").strip()
    snapshot=json.dumps({"entity":entity,"attribute":attribute,"value":value,"context":context,"valid_from":str(valid_from) if valid_from is not None else None,"valid_until":str(valid_until) if valid_until is not None else None,"confidence":confidence,"original_input":original_input},ensure_ascii=False,default=str)
    try: confidence=float(confidence)
    except (TypeError,ValueError): confidence=-1
    source=source or create_source(session)
    if not entity or not attribute or not value or len(entity)>200 or len(attribute)>200 or not 0<=confidence<=1:
        _log(session,"REJECT","Entity, attribute, and value are required; confidence must be between 0 and 1.",1.0,source_id=source.id,incoming_snapshot=snapshot); session.flush()
        return {"outcome":"REJECT","reason":"Invalid input: entity, attribute, value, or confidence failed validation.","memory":None,"compared":None,"confidence":1.0}
    start=valid_from or now()
    end=valid_until
    try:
        if isinstance(start,str): start=datetime.fromisoformat(start)
        if isinstance(end,str) and end: end=datetime.fromisoformat(end)
    except ValueError:
        reason="valid_from and valid_until must be ISO formatted dates or timestamps"
        _log(session,"REJECT",reason,1,source_id=source.id,incoming_snapshot=snapshot); session.flush()
        return {"outcome":"REJECT","reason":reason,"memory":None,"compared":None,"confidence":1.0}
    if end and end<=start:
        reason="valid_until must be later than valid_from"; _log(session,"REJECT",reason,1,source_id=source.id,incoming_snapshot=snapshot); session.flush()
        return {"outcome":"REJECT","reason":reason,"memory":None,"compared":None,"confidence":1.0}
    key=(normalized(entity),normalized(attribute),normalized(context))
    candidates=[m for m in session.scalars(select(Memory).where(Memory.status.notin_(["rejected","deleted"]))) if (normalized(m.entity),normalized(m.attribute),normalized(m.context))==key]
    target=session.get(Memory,modify_memory_id) if modify_memory_id is not None else None
    if modify_memory_id is not None and (not target or target.status!="active"):
        reason="The selected memory to modify does not exist or is no longer active."
        _log(session,"REJECT",reason,1,source_id=getattr(source,"id",None),incoming_snapshot=snapshot); session.flush()
        return {"outcome":"REJECT","reason":reason,"memory":None,"compared":None,"confidence":1.0}
    if target and target not in candidates: candidates.insert(0,target)
    exact_target_unchanged=bool(target and (normalized(target.entity),normalized(target.attribute),normalized(target.context),normalized(target.value))==(normalized(entity),normalized(attribute),normalized(context),normalized(value)))
    overlaps=[m for m in candidates if (m.valid_until is None or m.valid_until>start) and (end is None or m.valid_from<end)]
    duplicate=target if exact_target_unchanged else next((m for m in overlaps if m is not target and normalized(m.value)==normalized(value)),None)
    if duplicate:
        reason=f"Duplicate of memory #{duplicate.id}: normalized entity, attribute, context, and value match."
        _log(session,"REJECT",reason,.99,None,duplicate,source.id,snapshot); session.flush()
        return {"outcome":"REJECT","reason":reason,"memory":duplicate,"compared":duplicate,"confidence":.99}
    incoming=Memory(entity=entity,attribute=attribute,value=value,context=context,source_id=source.id,
        original_input=original_input or f"{entity}: {attribute} = {value}",confidence=confidence,
        valid_from=start,valid_until=end,review_required=float(confidence)<.5)
    session.add(incoming); session.flush()
    overlapping=target if target else (max(overlaps,key=lambda m:m.valid_from) if overlaps else None)
    temporal_ambiguous=bool(overlapping and (start<=overlapping.valid_from or (end and (overlapping.valid_until is None or end<overlapping.valid_until))))
    tentative=bool(re.search(r"\b(might|maybe|possibly|perhaps|rumou?red|unsure|i think)\b",original_input or "",re.I))
    if confidence<.5 or tentative:
        incoming.review_required=True; outcome="REVIEW_REQUIRED"; reason="Low confidence or tentative wording; retained as unverified evidence pending human review."
        session.add(ConflictEvent(incoming_memory_id=incoming.id,existing_memory_id=overlapping.id if overlapping else None,conflict_type="low_confidence",explanation=reason))
        if overlapping: session.add(Relationship(from_memory_id=incoming.id,to_memory_id=overlapping.id,relation_type="CONTRADICTS",explanation=reason))
    elif temporal_ambiguous:
        incoming.review_required=True; outcome="REVIEW_REQUIRED"
        reason=f"The requested validity interval partially overlaps memory #{overlapping.id}; an automatic update could create an invalid or ambiguous timeline."
        session.add(ConflictEvent(incoming_memory_id=incoming.id,existing_memory_id=overlapping.id,conflict_type="temporal_overlap",explanation=reason))
        session.add(Relationship(from_memory_id=incoming.id,to_memory_id=overlapping.id,relation_type="CONTRADICTS",explanation=reason))
    elif overlapping and normalized(overlapping.value)==normalized(value):
        outcome="REJECT"; reason=f"Duplicate of memory #{overlapping.id}."; incoming.status="rejected"
    elif overlapping and (force_update or target):
        outcome="MODIFY"; reason=f"Explicit correction: memory #{overlapping.id} is preserved as the prior version."
        overlapping.status="modified"; overlapping.valid_until=start; incoming.version_of=overlapping.id
        session.add(Relationship(from_memory_id=incoming.id,to_memory_id=overlapping.id,relation_type="RELATED_TO",explanation="New corrected version"))
    elif overlapping and (source.verification_status=="verified" or confidence>=.85 and overlapping.confidence<.85):
        outcome="REPLACE"; reason=f"Higher-reliability evidence updates overlapping memory #{overlapping.id}; historical record retained."
        overlapping.status="superseded"; overlapping.valid_until=start
        session.add(Relationship(from_memory_id=incoming.id,to_memory_id=overlapping.id,relation_type="SUPERSEDES",explanation=reason))
    elif overlapping:
        outcome="REVIEW_REQUIRED"; incoming.review_required=True
        reason=f"Conflicting value overlaps memory #{overlapping.id}; available source reliability and confidence do not establish which is correct."
        session.add(ConflictEvent(incoming_memory_id=incoming.id,existing_memory_id=overlapping.id,conflict_type="value_conflict",explanation=reason))
        session.add(Relationship(from_memory_id=incoming.id,to_memory_id=overlapping.id,relation_type="CONTRADICTS",explanation=reason))
    elif candidates:
        outcome="COEXIST"; reason="Same fact key, but contexts or validity periods do not overlap; both records remain available."
        session.add(Relationship(from_memory_id=incoming.id,to_memory_id=candidates[0].id,relation_type="RELATED_TO",explanation=reason))
    else:
        outcome="COEXIST"; reason="No conflicting active memory found; stored as a new fact."
    _log(session,outcome,reason,round(float(confidence),3),incoming,overlapping,source.id); session.flush()
    return {"outcome":outcome,"reason":reason,"memory":incoming,"compared":overlapping,"confidence":round(float(confidence),3)}

def add_relationship(session, from_memory_id, to_memory_id, relation_type, explanation=""):
    allowed={"SUPERSEDES","CONTRADICTS","SUPPORTS","DEPENDS_ON","RELATED_TO"}
    if relation_type not in allowed: raise ValueError(f"relation_type must be one of {', '.join(sorted(allowed))}")
    if from_memory_id==to_memory_id: raise ValueError("A memory cannot relate to itself")
    if not session.get(Memory,from_memory_id) or not session.get(Memory,to_memory_id): raise ValueError("Both memories must exist")
    row=Relationship(from_memory_id=from_memory_id,to_memory_id=to_memory_id,relation_type=relation_type,explanation=(explanation or "").strip())
    session.add(row); session.flush(); return row

def resolve_review(session, event_id, resolution, note=""):
    event=session.get(ConflictEvent,event_id)
    if not event or event.resolution_status!="pending": return False
    new=session.get(Memory,event.incoming_memory_id); old=session.get(Memory,event.existing_memory_id) if event.existing_memory_id else None
    resolution=resolution.lower()
    if resolution=="approve" and new: new.review_required=False
    elif resolution=="reject" and new: new.status="rejected"; new.review_required=False
    elif resolution=="resolve" and new and old:
        end=new.valid_until
        if new.valid_from<old.valid_from:
            new.valid_until=min((x for x in (end,old.valid_from) if x is not None),default=old.valid_from)
        elif new.valid_from==old.valid_from:
            new.valid_from=old.valid_from+timedelta(microseconds=1)
            old.status="superseded"; old.valid_until=new.valid_from
        elif end and (old.valid_until is None or end<old.valid_until):
            continuation=Memory(entity=old.entity,attribute=old.attribute,value=old.value,context=old.context,source_id=old.source_id,
                original_input=old.original_input,confidence=old.confidence,valid_from=end,valid_until=old.valid_until,
                status="active",version_of=old.id,review_required=old.review_required)
            old.status="modified"; old.valid_until=new.valid_from; session.add(continuation); session.flush()
            session.add(Relationship(from_memory_id=continuation.id,to_memory_id=new.id,relation_type="RELATED_TO",explanation="Prior fact resumes after the resolved time-limited update"))
        else:
            old.status="superseded"; old.valid_until=new.valid_from
        new.review_required=False
        session.add(Relationship(from_memory_id=new.id,to_memory_id=old.id,relation_type="SUPERSEDES",explanation=note or "Human resolved conflict in favor of incoming memory"))
    else: return False
    event.resolution_status=resolution; event.explanation += (" Human decision: "+(note or resolution)+".")
    _log(session,"HUMAN_"+resolution.upper(),note or "Human reviewed pending decision.",1,new,old,new.source_id); session.flush(); return True

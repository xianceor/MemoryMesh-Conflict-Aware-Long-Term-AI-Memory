"""Context-aware deterministic retrieval with provenance and temporal filters."""
import calendar
import re
from datetime import datetime
from sqlalchemy import select
from database import Memory, Source, ConflictEvent, Relationship, now
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    TfidfVectorizer=None

STOPWORDS={"what","does","use","used","which","current","currently","did","in","during","show","all","history","historical","facts","fact","for","about","the","a","an","of","is","are","from","have","has","version","tell","me","was","were","on","at","to","and","or","with","memory","memories","source","sources","confidence","low","uncertain","uncertainty","conflict","conflicting","contradictory","contradiction","contradictions","explain","explanation"}
MONTHS={name.lower():i for i,name in enumerate(calendar.month_name) if name}

def _month_date(query, rows):
    match=re.search(r"\b("+"|".join(MONTHS)+r")\b(?:\s+(19\d{2}|20\d{2}))?",query,re.I)
    if not match: return None
    years=[int(match.group(2))] if match.group(2) else []
    if not years:
        counts={}
        for m in rows: counts[m.valid_from.year]=counts.get(m.valid_from.year,0)+1
        if not counts: return None
        years=[max(counts,key=lambda y:(counts[y],y))]
    month=MONTHS[match.group(1).lower()]; year=years[0]
    return datetime(year,month,calendar.monthrange(year,month)[1],23,59,59,999999)

def retrieve(session, query, when=None, context=None):
    q=(query or "").lower()
    if not q.strip():
        return {"answer":"I cannot answer reliably: enter a query to retrieve evidence.","memories":[],"explanation":"An empty query does not identify evidence to retrieve."}
    all_rows=list(session.scalars(select(Memory).where(Memory.status.notin_(["rejected","deleted"]))))
    entities=sorted({m.entity for m in all_rows if m.entity.lower() in q},key=len,reverse=True)
    entity_rows=[m for m in all_rows if not entities or m.entity in entities]
    try: explicit_date=datetime.fromisoformat(when) if isinstance(when,str) else when
    except ValueError:
        return {"answer":"I cannot answer reliably: the requested date is invalid.","memories":[],"explanation":"Provide an ISO formatted date for an as-of query."}
    historical=bool(re.search(r"\b(history|historical|previous|before|used to|timeline|all versions)\b",q))
    contradiction=bool(re.search(r"\b(conflict|contradict|contradiction|disagree)\w*\b",q))
    uncertain=bool(re.search(r"\b(low confidence|uncertain|uncertainty|unreliable)\b",q))
    source_intent=bool(re.search(r"\b(source|provenance|where did|who said)\b",q))
    when=explicit_date or _month_date(q,entity_rows)
    rows=entity_rows
    if contradiction:
        events=list(session.scalars(select(ConflictEvent).order_by(ConflictEvent.created_at.desc())))
        ids=set()
        for event in events:
            pair=[session.get(Memory,event.incoming_memory_id),session.get(Memory,event.existing_memory_id) if event.existing_memory_id else None]
            if not entities or any(m and m.entity in entities for m in pair): ids.update(m.id for m in pair if m and m.status not in ("deleted","rejected"))
        if ids: rows=[m for m in all_rows if m.id in ids]
        else:
            rels=list(session.scalars(select(Relationship).where(Relationship.relation_type=="CONTRADICTS")))
            ids={i for r in rels for i in (r.from_memory_id,r.to_memory_id)}
            rows=[m for m in all_rows if m.id in ids and (not entities or m.entity in entities)]
    elif uncertain:
        rows=[m for m in entity_rows if m.review_required or m.confidence<.6]
    elif source_intent:
        rows=[m for m in entity_rows if not entities or m.entity in entities]
    if context: rows=[m for m in rows if context.lower() in m.context.lower()]
    if when:
        rows=[m for m in rows if m.valid_from<=when and (m.valid_until is None or m.valid_until>when)]
    elif not historical and not contradiction and not uncertain and not source_intent:
        current=now()
        rows=[m for m in rows if m.valid_from<=current and (m.valid_until is None or m.valid_until>current)]
    tokens={t for t in re.findall(r"[a-z0-9.]+",q) if len(t)>2 and t not in STOPWORDS and t not in MONTHS and not t.isdigit()}
    scored=[]
    for m in rows:
        source=session.get(Source,m.source_id)
        doc=f"{m.entity} {m.attribute} {m.value} {m.context}"+(f" {source.description} {source.source_type}" if source else "")
        low=doc.lower()
        score=sum(1 for t in tokens if t in low)
        if not tokens or score: scored.append((score,m))
    used_tfidf=False
    if not scored and rows and tokens and TfidfVectorizer:
        documents=[]
        for m in rows:
            source=session.get(Source,m.source_id)
            documents.append(f"{m.entity} {m.attribute} {m.value} {m.context} {source.description if source else ''} {source.source_type if source else ''}")
        try:
            matrix=TfidfVectorizer(ngram_range=(1,2),stop_words="english").fit_transform([query]+documents)
            scores=cosine_similarity(matrix[0:1],matrix[1:]).ravel()
            scored=[(float(score),m) for score,m in zip(scores,rows) if score>=.12]
            used_tfidf=bool(scored)
        except ValueError:
            pass
    scored.sort(key=lambda x:(x[0],x[1].confidence,x[1].valid_from),reverse=True)
    picked=[m for _,m in scored[:12]]
    if not picked:
        return {"answer":"I cannot answer reliably: no matching evidence was found.","memories":[],"explanation":"No matching entity, time period, intent, or fact evidence was found."}
    sources={s.id:s for s in session.scalars(select(Source))}
    lines=[]
    for m in picked:
        src=sources.get(m.source_id)
        lines.append(f"{m.entity} — {m.attribute}: {m.value} (context: {m.context}; valid from {m.valid_from:%Y-%m-%d}"+(f" to {m.valid_until:%Y-%m-%d}" if m.valid_until else "; currently open")+f"; confidence {m.confidence:.0%}; source {src.description if src else 'unknown'}; status {m.status}).")
    if contradiction: lead="Related conflicting evidence: "
    elif uncertain: lead="Low confidence or review flagged evidence: "
    elif historical: lead="Historical memory records: "
    else: lead=""
    answer=lead+" ".join(lines)
    if any(m.review_required for m in picked): answer="Evidence found, but at least one result needs human review. "+answer
    why="Matched facts with their validity, confidence, context, and provenance."
    if used_tfidf: why+=" A local TF-IDF similarity fallback selected the closest lexical evidence."
    if when: why+=f" Applied as-of date {when:%Y-%m-%d}."
    elif historical: why+=" Included historical versions."
    else: why+=" Current-time queries exclude future and expired facts."
    return {"answer":answer,"memories":picked,"explanation":why}

import json
import streamlit as st
import pandas as pd
from datetime import datetime
from sqlalchemy import select, func
from database import SessionLocal, Memory, Source, Relationship, ConflictEvent, DecisionLog, init_db, now
from memory_engine import add_memory, add_relationship, create_source, resolve_review
from retrieval_engine import retrieve
from temporal_engine import at_date
from graph_engine import build_pyvis
from seed_data import reset_demo_data, run_scenario

st.set_page_config(page_title="MemoryMesh",page_icon="🧠",layout="wide")
st.markdown("""<style>
.stApp{background:#090d18;color:#e8edf7}.block-container{padding-top:2rem;padding-bottom:4rem;max-width:1440px}
section[data-testid="stSidebar"]{background:#0d1322;border-right:1px solid #1c2638}
section[data-testid="stSidebar"] .block-container{padding-top:1.6rem}
h1,h2,h3{color:#f1f5fb;letter-spacing:-.035em} h1{font-size:2.25rem} h2{font-size:1.5rem} h3{font-size:1.12rem}
[data-testid="stCaptionContainer"],small{color:#97a5b9}
[data-testid="stMetric"]{background:linear-gradient(145deg,#111a2a,#0e1523);border:1px solid #202c40;padding:18px 20px;border-radius:14px;box-shadow:0 10px 28px #02061733}
[data-testid="stMetricLabel"]{color:#92a1b6;font-size:.8rem;font-weight:600;letter-spacing:.025em}
[data-testid="stMetricValue"]{color:#f1f5fb;font-size:1.8rem;font-weight:700}
[data-testid="stMetricDelta"]{font-size:.75rem}
.stButton>button,.stFormSubmitButton>button{border-radius:9px;border:1px solid #2b3b55;background:#141f31;color:#e9f1ff;font-weight:650;min-height:2.65rem;transition:all .16s ease}
.stButton>button:hover,.stFormSubmitButton>button:hover{border-color:#44b8d4;color:#fff;background:#17283c}
.stButton>button[kind="primary"]{background:#5b6df0;border-color:#6879ff;color:white}
[data-testid="stDataFrame"]{border:1px solid #202b3d;border-radius:12px;overflow:hidden}
[data-testid="stExpander"]{background:#101827;border:1px solid #202b3d;border-radius:12px}
[data-testid="stForm"]{background:#0e1523;border:1px solid #202b3d;border-radius:14px;padding:1rem}
[data-testid="stRadio"] label{color:#b7c3d4;font-weight:550}
.mm-brand{font-weight:800;font-size:1.15rem;letter-spacing:-.04em;color:#edf4ff;padding:0 0 .1rem}
.mm-brand span{color:#7c8cff}.mm-kicker{font-size:.72rem;text-transform:uppercase;letter-spacing:.14em;font-weight:750;color:#72d6e6}
.mm-hero{position:relative;overflow:hidden;border:1px solid #25344a;border-radius:22px;padding:35px 38px;background:radial-gradient(ellipse at 87% 0%,#35429a55,transparent 40%),linear-gradient(120deg,#111b2d 0%,#111726 63%,#15213b 100%);margin:0 0 1.35rem}
.mm-hero:after{content:"";position:absolute;right:8%;top:24%;width:230px;height:230px;border:1px solid #8490ff25;border-radius:50%;box-shadow:0 0 0 28px #8490ff08,0 0 0 58px #8490ff06;pointer-events:none}
.mm-hero h1{font-size:2.65rem;line-height:1.08;max-width:750px;margin:.65rem 0 .8rem;color:#f5f7ff}
.mm-hero p{color:#abb8cb;max-width:690px;font-size:1rem;line-height:1.65;margin:0}
.mm-hero .mm-highlight{color:#93a2ff}.mm-panel{height:100%;background:#0e1523;border:1px solid #202b3d;border-radius:15px;padding:19px 21px}
.mm-panel-title{font-size:.72rem;color:#92a2b8;text-transform:uppercase;letter-spacing:.11em;font-weight:750;margin-bottom:13px}
.mm-flow{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.mm-chip{border:1px solid #273750;background:#111d30;border-radius:9px;padding:10px 12px;color:#e6edfa;font-size:.83rem;font-weight:650}
.mm-arrow{color:#687992;font-size:1.1rem}.mm-muted{color:#91a0b5;font-size:.86rem;line-height:1.55}
.mm-statline{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:10px 0;border-bottom:1px solid #202b3d;color:#b6c2d4;font-size:.86rem}.mm-statline:last-child{border:0}
.mm-dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#65d6b1;margin-right:8px;box-shadow:0 0 12px #65d6b155}
.mm-outcome{font-size:.72rem;font-weight:800;letter-spacing:.08em;border-radius:99px;padding:5px 9px;background:#172641;color:#9bb6ff}
.mm-timeline{display:flex;align-items:center;gap:12px;margin:13px 0 3px}.mm-time{font-size:.68rem;color:#7f8fa8;margin-bottom:5px}.mm-fact{border:1px solid #26354b;background:#111a29;border-radius:10px;padding:11px 13px;color:#dce7f7;font-size:.8rem}.mm-fact.old{opacity:.68;text-decoration:line-through;text-decoration-color:#70809a}.mm-fact.new{border-color:#3d5f75;background:#10232c}.mm-timeline-arrow{color:#75d5d7;font-weight:800}
.mm-section{padding-top:1.05rem}.mm-section-head{display:flex;justify-content:space-between;align-items:end;gap:12px;margin-bottom:.85rem}
</style>""",unsafe_allow_html=True)
init_db()
with SessionLocal() as s:
    if s.scalar(select(func.count()).select_from(Memory))==0: reset_demo_data(s)
st.sidebar.markdown('<div class="mm-brand">memory<span>mesh</span></div><div class="mm-muted">LONG-TERM MEMORY SYSTEM</div><br>',unsafe_allow_html=True)
page=st.sidebar.radio("WORKSPACE",["Dashboard","Memory Explorer","Conflict Center","Memory Graph","Query Interface","Demonstration Lab"],key="nav")
st.sidebar.markdown("<div style='height:1px;background:#202b3d;margin:1.1rem 0'></div><div class='mm-muted'>Local-first · Rule-based<br>No API keys required</div>",unsafe_allow_html=True)

if page!="Dashboard":
    st.markdown(f"<div class='mm-kicker'>MEMORYMESH <span style='color:#53637a'>/</span> {page.upper()}</div>",unsafe_allow_html=True)

def memory_form(key="new"):
    with st.form(key):
        c1,c2=st.columns(2); entity=c1.text_input("Entity",placeholder="Server A"); attribute=c2.text_input("Attribute",placeholder="runtime")
        value=c1.text_input("Value"); context=c2.text_input("Context",value="general")
        c1,c2=st.columns(2); confidence=c1.slider("Confidence",0.0,1.0,.75,.01); source_desc=c2.text_input("Source description",value="User supplied information")
        c1,c2=st.columns(2); source_type=c1.selectbox("Source type",["user_input","imported_json","system_generated","demonstration"]); verification=c2.selectbox("Source verification",["unverified","verified"],help="Only mark verified when there is independent supporting evidence.")
        original=st.text_area("Original information (preserved)"); force=st.checkbox("This is an explicit correction")
        submitted=st.form_submit_button("Submit memory",width="stretch")
    if submitted:
        with SessionLocal() as s:
            src=create_source(s,source_type,source_desc,verification)
            result=add_memory(s,entity,attribute,value,context,src,confidence,original_input=original or None,force_update=force); s.commit()
            (st.success if result["outcome"] not in ("REJECT","REVIEW_REQUIRED") else st.warning)(f"{result['outcome']}: {result['reason']}")

if page=="Dashboard":
    st.markdown("""<section class="mm-hero">
      <div class="mm-kicker">CONFLICT-AWARE LONG-TERM MEMORY</div>
      <h1>Facts change.<br><span class="mm-highlight">Memory should keep up.</span></h1>
      <p>MemoryMesh tracks what changed, what conflicts, and where each claim came from. It preserves the past, keeps context attached, and asks a human when the evidence is not enough.</p>
    </section>""",unsafe_allow_html=True)
    cta,local=st.columns([1,2],vertical_alignment="center")
    if cta.button("▶  Walk through a live conflict",type="primary",width="stretch",on_click=lambda:st.session_state.update(nav="Demonstration Lab")):
        pass
    local.markdown("<div class='mm-muted'>A transparent, local rule engine. No hosted model and no API key.</div>",unsafe_allow_html=True)
    with SessionLocal() as s:
        dashboard_memories=list(s.scalars(select(Memory)))
        total=len(dashboard_memories); current_time=now()
        active=sum(1 for m in dashboard_memories if m.status not in ("rejected","deleted") and m.valid_from<=current_time and (m.valid_until is None or m.valid_until>current_time))
        historical=s.scalar(select(func.count()).select_from(Memory).where(Memory.status.in_(["superseded","modified"]))) or 0
        conflicts=s.scalar(select(func.count()).select_from(ConflictEvent)) or 0; pending=s.scalar(select(func.count()).select_from(ConflictEvent).where(ConflictEvent.resolution_status=="pending")) or 0
        avg=s.scalar(select(func.avg(Memory.confidence))) or 0
        st.markdown("<div class='mm-section'></div>",unsafe_allow_html=True)
        cols=st.columns(4)
        for col,label,val in zip(cols,["Stored facts","Currently valid","In history","Need a human"],[total,active,historical,pending]): col.metric(label,val)
        st.markdown("<div class='mm-section'></div>",unsafe_allow_html=True)
        st.markdown("### Try a new fact")
        st.markdown("<div class='mm-muted'>This writes to the live database. Submit a fact that matches something already stored to see the engine compare it, choose an outcome, and explain why.</div>",unsafe_allow_html=True)
        with st.form("dashboard_live_trial"):
            x1,x2=st.columns(2)
            trial_entity=x1.text_input("Entity",placeholder="Server A")
            trial_attribute=x2.text_input("Attribute",placeholder="runtime")
            trial_value=x1.text_input("New value",placeholder="Python 3.12")
            trial_context=x2.text_input("Context",value="production")
            x1,x2=st.columns(2)
            trial_confidence=x1.slider("Evidence confidence",0.0,1.0,.80,.01)
            trial_source=x2.text_input("Where did this come from?",placeholder="Operations migration note")
            trial_source_type=st.selectbox("Source type",["user_input","imported_json","system_generated","demonstration"])
            trial_verification=st.selectbox("Source verification",["unverified","verified"])
            trial_date=st.date_input("Valid from",value=pd.Timestamp.today().date())
            trial_submit=st.form_submit_button("Evaluate and save this fact",type="primary",width="stretch")
        if trial_submit:
            with SessionLocal() as trial_session:
                src=create_source(trial_session,trial_source_type,trial_source or "User supplied information",trial_verification)
                original=f"{trial_entity}: {trial_attribute} = {trial_value} ({trial_context})"
                decision=add_memory(trial_session,trial_entity,trial_attribute,trial_value,trial_context,src,
                    trial_confidence,datetime.combine(trial_date,datetime.min.time()),original_input=original)
                trial_session.commit()
                new_id=decision["memory"].id if decision["memory"] else None
                compared_id=decision["compared"].id if decision["compared"] else None
                st.session_state["trial_feedback"]={"outcome":decision["outcome"],"reason":decision["reason"],
                    "new_id":new_id,"compared_id":compared_id,"confidence":decision["confidence"]}
        if st.session_state.get("trial_feedback") and st.button("Clear last result",key="clear_trial_feedback"):
            st.session_state.pop("trial_feedback",None)
        feedback=st.session_state.get("trial_feedback")
        if feedback:
            outcome=feedback["outcome"]
            st.markdown(f"<div class='mm-panel' style='margin-top:12px'><div class='mm-panel-title'>LIVE ENGINE RESULT</div><span class='mm-outcome'>{outcome}</span><div style='margin-top:12px;color:#e8eefb;font-weight:650'>{feedback['reason']}</div><div class='mm-muted' style='margin-top:7px'>Decision confidence: {feedback['confidence']:.0%} · saved in SQLite</div></div>",unsafe_allow_html=True)
            if feedback["new_id"] or feedback["compared_id"]:
                with SessionLocal() as trial_session:
                    ids=list(dict.fromkeys(i for i in (feedback["compared_id"],feedback["new_id"]) if i))
                    checked=[trial_session.get(Memory,i) for i in ids]
                    st.dataframe(pd.DataFrame([{"Memory":f"#{m.id}","Entity":m.entity,"Fact":f"{m.attribute}: {m.value}","Context":m.context,"Status":m.status,"Valid from":m.valid_from,"Valid until":m.valid_until} for m in checked if m]),width="stretch",hide_index=True)
        left,right=st.columns([1.15,1],gap="large")
        with left:
            st.markdown("<div class='mm-panel'><div class='mm-panel-title'>What MemoryMesh decides</div><div class='mm-statline'><span>Confident update</span><span class='mm-outcome'>REPLACE</span></div><div class='mm-statline'><span>Explicit correction</span><span class='mm-outcome'>MODIFY</span></div><div class='mm-statline'><span>Different context or time</span><span class='mm-outcome'>COEXIST</span></div><div class='mm-statline'><span>Duplicate or invalid</span><span class='mm-outcome'>REJECT</span></div><div class='mm-statline'><span>Conflicting, weak evidence</span><span class='mm-outcome'>REVIEW</span></div></div>",unsafe_allow_html=True)
        with right:
            st.markdown("<div class='mm-panel'><div class='mm-panel-title'>One fact, two points in time</div><div class='mm-muted'>Server A · production runtime</div><div class='mm-timeline'><div><div class='mm-time'>JANUARY</div><div class='mm-fact old'>Python 3.10</div></div><div class='mm-timeline-arrow'>→</div><div><div class='mm-time'>MARCH</div><div class='mm-fact new'>Python 3.12 · current</div></div></div><div class='mm-muted'>The earlier value stays queryable as history. The new value is current only from its effective date.</div></div>",unsafe_allow_html=True)
        st.markdown("<div class='mm-section'></div>",unsafe_allow_html=True)
        st.markdown(f"### Live workspace <span class='mm-muted' style='font-size:.9rem;font-weight:400'>· actual SQLite records</span>",unsafe_allow_html=True)
        a,b=st.columns([1.2,1],gap="large")
        with a:
            st.markdown("<div class='mm-panel-title'>Recent memory activity</div>",unsafe_allow_html=True)
        recent=list(s.scalars(select(Memory).order_by(Memory.created_at.desc()).limit(12)))
        with a:
            st.dataframe(pd.DataFrame([{"Entity":m.entity,"Fact":f"{m.attribute}: {m.value}","Context":m.context,"Status":m.status} for m in recent]),width="stretch",hide_index=True)
        logs=list(s.scalars(select(DecisionLog).order_by(DecisionLog.created_at.desc()).limit(100)))
        with b:
            st.markdown("<div class='mm-panel-title'>Decision trail</div>",unsafe_allow_html=True)
            if logs:
                counts=pd.Series([x.outcome for x in logs]).value_counts().rename_axis("Decision").reset_index(name="Count")
                st.bar_chart(counts.set_index("Decision"),color="#7c8cff")
            else: st.info("New decisions appear here as facts are submitted.")
            st.markdown(f"<div class='mm-muted'><span class='mm-dot'></span>{conflicts} recorded conflict events · average confidence {avg:.0%}</div>",unsafe_allow_html=True)
        with st.expander("Recent decision audit trail"):
            audit=[]
            for log in logs[:30]:
                incoming=s.get(Memory,log.incoming_memory_id) if log.incoming_memory_id else None
                compared=s.get(Memory,log.compared_memory_id) if log.compared_memory_id else None
                src=s.get(Source,log.source_id) if log.source_id else None
                audit.append({"Time":log.created_at,"Outcome":log.outcome,"Incoming":f"{incoming.entity}: {incoming.attribute} = {incoming.value}" if incoming else log.incoming_snapshot or "—","Compared":f"{compared.entity}: {compared.attribute} = {compared.value}" if compared else "—","Reason":log.reason,"Confidence":log.confidence,"Source":src.description if src else "—"})
            if audit: st.dataframe(pd.DataFrame(audit),hide_index=True,width="stretch")
            else: st.info("No decision has been recorded yet.")
elif page=="Memory Explorer":
    st.title("Memory Explorer"); memory_form()
    with st.expander("Import memories from JSON"):
        st.caption('Upload a JSON array or an object with a "memories" array. Each item needs entity, attribute, and value; optional fields are context, confidence, valid_from, valid_until, and original_input.')
        upload=st.file_uploader("Memory JSON",type=["json"],key="memory_json_upload")
        if upload and upload.size>2_000_000: st.error("JSON import is limited to 2 MB.")
        elif upload and st.button("Import and evaluate records",key="import_json_button"):
            try:
                payload=json.loads(upload.getvalue().decode("utf-8"))
                records=payload.get("memories") if isinstance(payload,dict) else payload
                if not isinstance(records,list) or not records or not all(isinstance(item,dict) for item in records):
                    raise ValueError('Expected a non-empty JSON array of memory objects or an object containing "memories".')
                with SessionLocal() as import_session:
                    src=create_source(import_session,"imported_json",f"JSON import: {upload.name}","unverified")
                    imported=[]
                    for i,item in enumerate(records,1):
                        try:
                            as_text=lambda value:"" if value is None else str(value)
                            result=add_memory(import_session,as_text(item.get("entity")),as_text(item.get("attribute")),as_text(item.get("value")),
                                as_text(item.get("context","general")) or "general",src,item.get("confidence",.7),item.get("valid_from"),
                                item.get("valid_until"),as_text(item.get("original_input")) or None)
                            imported.append({"Row":i,"Outcome":result["outcome"],"Reason":result["reason"]})
                        except (AttributeError,TypeError,ValueError) as exc:
                            imported.append({"Row":i,"Outcome":"REJECT","Reason":f"Invalid field value: {exc}"})
                    import_session.commit()
                st.dataframe(pd.DataFrame(imported),hide_index=True,width="stretch")
            except (UnicodeDecodeError,json.JSONDecodeError,ValueError) as exc: st.error(f"Could not import JSON: {exc}")
    with SessionLocal() as s:
        allm=list(s.scalars(select(Memory).order_by(Memory.created_at.desc())))
        sources={src.id:src for src in s.scalars(select(Source))}
        entities=["All"]+sorted({m.entity for m in allm}); contexts=["All"]+sorted({m.context for m in allm})
        source_labels={i:f"#{i} · {v.description}" for i,v in sources.items()}
        c1,c2,c3,c4,c5=st.columns([1.2,1,1,1.5,1])
        term=c1.text_input("Search"); entity=c2.selectbox("Entity",entities); context=c3.selectbox("Context",contexts)
        source_pick=c4.selectbox("Source",["All"]+list(source_labels),format_func=lambda i:source_labels.get(i,"All"))
        statuses=["All"]+sorted({m.status for m in allm}); status_pick=c5.selectbox("Status",statuses)
        rows=[m for m in allm if (entity=="All" or m.entity==entity) and (context=="All" or m.context==context)
              and (source_pick=="All" or m.source_id==source_pick) and (status_pick=="All" or m.status==status_pick)
              and (term.lower() in f"{m.entity} {m.attribute} {m.value} {m.original_input} {sources.get(m.source_id).description if sources.get(m.source_id) else ''}".lower())]
        st.dataframe(pd.DataFrame([{"ID":m.id,"Entity":m.entity,"Attribute":m.attribute,"Value":m.value,"Context":m.context,"Source ID":m.source_id,"Confidence":m.confidence,"From":m.valid_from,"Until":m.valid_until,"Status":m.status,"Review":m.review_required} for m in rows]),width="stretch",hide_index=True)
        ids=[m.id for m in rows]
        if ids:
            selected=st.selectbox("Inspect or edit",ids,format_func=lambda i:f"#{i} — next: {next(x.entity+' / '+x.attribute+' = '+x.value for x in rows if x.id==i)}")
            m=s.get(Memory,selected); selected_source=s.get(Source,m.source_id)
            st.json({"original_input":m.original_input,"created_at":str(m.created_at),"updated_at":str(m.updated_at),"valid_from":str(m.valid_from),"valid_until":str(m.valid_until),"source_id":m.source_id,"source_type":selected_source.source_type,"source":selected_source.description,"verification_status":selected_source.verification_status,"confidence":m.confidence,"status":m.status,"review_required":m.review_required})
            with st.form("editmemory"):
                ne=st.text_input("Edit entity",m.entity); na=st.text_input("Edit attribute",m.attribute); nv=st.text_input("Edit value",m.value); nc=st.text_input("Edit context",m.context); save=st.form_submit_button("Save as preserved correction")
            if save:
                src=create_source(s,"user_input","Memory Explorer edit","unverified")
                res=add_memory(s,ne,na,nv,nc,src,m.confidence,original_input=f"Correction to memory #{m.id}: {ne} / {na} = {nv} ({nc})",force_update=True,modify_memory_id=m.id); s.commit(); st.success(res["outcome"]+": "+res["reason"]); st.rerun()
            confirm=st.checkbox(f"Confirm deletion of memory #{selected}")
            if confirm and st.button("Delete memory"):
                m.status="deleted"; s.commit(); st.success("Record soft deleted; historical data retained."); st.rerun()
elif page=="Conflict Center":
    st.title("Conflict Center")
    with SessionLocal() as s:
        events=list(s.scalars(select(ConflictEvent).order_by(ConflictEvent.created_at.desc())))
        if not events: st.info("No conflicts or review decisions recorded yet.")
        for e in events:
            new=s.get(Memory,e.incoming_memory_id); old=s.get(Memory,e.existing_memory_id) if e.existing_memory_id else None
            with st.expander(f"{e.conflict_type} · {e.resolution_status} · {e.created_at:%Y-%m-%d %H:%M}"):
                st.write("Existing:",f"{old.entity} · {old.attribute} = {old.value} ({old.context})" if old else "None")
                st.write("Incoming:",f"{new.entity} · {new.attribute} = {new.value} ({new.context})" if new else "Unavailable")
                if new:
                    incoming_source=s.get(Source,new.source_id)
                    st.write("Evidence:",{"incoming confidence":new.confidence,"incoming source":incoming_source.description if incoming_source else "Unknown","source verification":incoming_source.verification_status if incoming_source else "Unknown","existing confidence":old.confidence if old else None})
                st.write("Recommended action:","Resolve in favor of incoming if it is the accepted fact; otherwise reject it." if old else "Review the claim and approve or reject; no comparison memory is attached.")
                st.write(e.explanation)
                if e.resolution_status=="pending":
                    choices=("approve","reject","resolve") if old else ("approve","reject")
                    review_cols=st.columns(len(choices))
                    for col,choice in zip(review_cols,choices):
                        if col.button(choice.title(),key=f"{e.id}-{choice}"):
                            resolve_review(s,e.id,choice,"Resolved in Conflict Center"); s.commit(); st.rerun()
elif page=="Memory Graph":
    st.title("Memory Graph"); st.caption("Database backed entities, facts, and stored relationships.")
    with SessionLocal() as s:
        st.markdown("**Relations:** 🔵 supersedes · 🔴 contradicts · 🟢 supports · 🟣 depends on · ⚪ related")
        graph_memories=list(s.scalars(select(Memory).order_by(Memory.entity,Memory.id)))
        if len(graph_memories)>=2:
            with st.expander("Add a relationship"):
                with st.form("relationship_form"):
                    labels={m.id:f"#{m.id} {m.entity} · {m.attribute}: {m.value[:55]}" for m in graph_memories}
                    left,right=st.columns(2)
                    from_id=left.selectbox("From memory",labels,format_func=lambda i:labels[i])
                    to_id=right.selectbox("To memory",[i for i in labels if i!=from_id],format_func=lambda i:labels[i])
                    rel_type=st.selectbox("Relationship type",["SUPERSEDES","CONTRADICTS","SUPPORTS","DEPENDS_ON","RELATED_TO"])
                    explanation=st.text_input("Why are these related?")
                    save_rel=st.form_submit_button("Add relationship")
                if save_rel:
                    try:
                        add_relationship(s,from_id,to_id,rel_type,explanation); s.commit(); st.success("Relationship saved and added to the graph."); st.rerun()
                    except ValueError as exc: s.rollback(); st.error(str(exc))
        try:
            from streamlit.components.v1 import html
            html(build_pyvis(s).generate_html(),height=590,scrolling=True)
        except Exception as e: st.error(f"Graph could not render: {e}")
elif page=="Query Interface":
    st.title("Query Interface"); query=st.text_input("Ask about stored memory",placeholder="What runtime does Server A use in production?")
    c1,c2=st.columns(2); date=c1.date_input("Historical date (optional)",value=None); context=c2.text_input("Context filter (optional)")
    if st.button("Retrieve",type="primary") and query:
        with SessionLocal() as s:
            result=retrieve(s,query,date.isoformat() if date else None,context or None); st.markdown("### Answer"); st.write(result["answer"]); st.caption("Retrieval: "+result["explanation"])
            for m in result["memories"]:
                with st.expander(f"#{m.id} · {m.entity} / {m.attribute} = {m.value}"):
                    src=s.get(Source,m.source_id); st.write({"original input":m.original_input,"source":src.description,"source type":src.source_type,"verification":src.verification_status,"confidence":m.confidence,"valid from":str(m.valid_from),"valid until":str(m.valid_until),"status":m.status,"context":m.context})
elif page=="Demonstration Lab":
    st.title("See memory handle change")
    st.markdown("<p class='mm-muted'>Pick a situation. MemoryMesh evaluates each fact with the same rules used everywhere else, then shows the decision and records it in SQLite.</p>",unsafe_allow_html=True)
    names=["Version Update","Contextual Coexistence","Contradictory Information","Duplicate Detection","Low Confidence","Memory Modification"]
    selected=st.selectbox("Choose a scenario",names)
    details={
      "Version Update":("An infrastructure upgrade arrives with strong evidence.","Server A runtime = Python 3.10 · Jan 1","Server A migrated to Python 3.12 · Mar 1","REPLACE — retain Python 3.10 as historical; activate Python 3.12."),
      "Contextual Coexistence":("Two environments use different versions at the same time.","Server A · production · Python 3.12","Server A · development · Python 3.10","COEXIST — context makes both facts true."),
      "Contradictory Information":("Two sources disagree and neither is strong enough to win.","Database backups · production · daily","Database backups · production · weekly","REVIEW REQUIRED — preserve both claims and ask a person."),
      "Duplicate Detection":("The same claim is submitted twice with different wording.","Server B OS · Ubuntu 24.04","Server B runs Ubuntu 24.04","REJECT — normalized facts match an existing memory."),
      "Low Confidence":("A tentative claim should not become established fact.","Server C database · confidence 30%","Server C might be running PostgreSQL 17","REVIEW REQUIRED — keep it marked uncertain."),
      "Memory Modification":("A user corrects a project deadline.","Project Alpha deadline · December 20","Correction: deadline is December 22","MODIFY — preserve the earlier value and record the correction.")}
    why,first,second,expected=details[selected]
    st.markdown(f"<div class='mm-panel'><div class='mm-panel-title'>THE SITUATION</div><div style='font-size:1.05rem;font-weight:650;color:#eef3ff;margin-bottom:14px'>{why}</div><div class='mm-flow'><div class='mm-chip'>{first}</div><span class='mm-arrow'>→</span><div class='mm-chip'>{second}</div></div><div class='mm-muted' style='margin-top:14px'><b style='color:#b7c7ff'>Expected behavior:</b> {expected}</div></div>",unsafe_allow_html=True)
    st.caption("These visible example inputs are submitted to the actual deterministic memory engine when you run the scenario.")
    c1,c2=st.columns(2)
    if c1.button("Run this scenario",type="primary",width="stretch"):
        with SessionLocal() as s:
            results=run_scenario(s,selected)
            st.markdown("### What the engine decided")
            for i,r in enumerate(results,1):
                st.markdown(f"<div class='mm-panel' style='margin:8px 0'><span class='mm-outcome'>{r['outcome']}</span><div style='margin-top:10px;color:#e2eafa;font-weight:650'>{r['memory'].entity} · {r['memory'].attribute}: {r['memory'].value}</div><div class='mm-muted' style='margin-top:5px'>{r['reason']}</div></div>",unsafe_allow_html=True)
            st.markdown("### Records now in memory")
            records=list(s.scalars(select(Memory).order_by(Memory.created_at.desc()).limit(len(results)+4)))
            st.dataframe(pd.DataFrame([{"ID":m.id,"Entity":m.entity,"Attribute":m.attribute,"Value":m.value,"Context":m.context,"Status":m.status,"Confidence":m.confidence} for m in records]),hide_index=True,width="stretch")
            with st.expander("Updated memory graph"):
                from streamlit.components.v1 import html
                html(build_pyvis(s).generate_html(),height=430,scrolling=True)
    if c2.button("Reset demonstration dataset"):
        with SessionLocal() as s: reset_demo_data(s)
        st.success("Demo corpus reset."); st.rerun()

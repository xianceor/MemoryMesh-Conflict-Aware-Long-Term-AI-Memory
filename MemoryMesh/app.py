"""MemoryMesh - Conflict-Aware Long-Term AI Memory (Streamlit UI).

All numbers shown here are computed from the SQLite database. The decision engine is rule-based Python;
the only "similarity" component is local TF-IDF. No LLM, no network calls.
"""
from __future__ import annotations

import html
import json
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from sqlalchemy import func, select

from database import (DEFAULT_DB_PATH, HISTORICAL_STATUSES, REL_TYPES, SOURCE_TYPES, ConflictEvent, DecisionLog,
                      Memory, MemoryRelationship, MemoryVersion, Source, VERIFICATION, make_engine,
                      make_session_factory, STATUSES)
from graph_engine import ENTITY_COLOR, REL_STYLE, STATUS_COLOR, build_nx, graph_stats, render_html
from memory_engine import LOW_CONFIDENCE_THRESHOLD, MemoryEngine, parse_statement, ParseError
from retrieval_engine import RetrievalEngine
from seed_data import (DEMO_SOURCE, reset_scenario, run_scenario, sandbox_engine, scenarios, seed_database,
                       seed_if_empty)
from temporal_engine import refresh_statuses, temporal_state

st.set_page_config(page_title="MemoryMesh", page_icon="\U0001F9E0", layout="wide", initial_sidebar_state="expanded")

DEC_COLORS = {"ADD": "#3b82f6", "REPLACE": "#8b5cf6", "MODIFY": "#06b6d4", "COEXIST": "#22c55e",
              "REJECT": "#ef4444", "REVIEW_REQUIRED": "#f59e0b"}
STATUS_PILL = {**STATUS_COLOR, "DELETED": "#334155"}
CSS = """
<style>
.block-container{padding-top:1.6rem;max-width:1400px}
h1,h2,h3{letter-spacing:-0.01em}
[data-testid="stSidebar"]{border-right:1px solid #1e2740}
[data-testid="stMetric"]{background:#131a2e;border:1px solid #232d4a;border-radius:12px;padding:14px 16px}
[data-testid="stMetricValue"]{font-size:1.9rem}
.mm-card{background:#131a2e;border:1px solid #232d4a;border-radius:12px;padding:14px 18px;margin-bottom:10px}
.mm-card.warn{border-color:#f59e0b66}.mm-card.good{border-color:#22c55e55}.mm-card.bad{border-color:#ef444466}
.mm-pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.74rem;font-weight:600;color:#fff;margin-right:6px;letter-spacing:.02em}
.mm-muted{color:#94a3b8;font-size:.85rem}
.mm-val{font-size:1.25rem;font-weight:650;color:#e2e8f0}
.mm-brand{font-size:1.35rem;font-weight:750;background:linear-gradient(90deg,#60a5fa,#a78bfa);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.mm-legend span{margin-right:16px;font-size:.82rem;color:#cbd5e1}
.mm-dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ infrastructure
@st.cache_resource
def get_engine():
    eng = make_engine(DEFAULT_DB_PATH)
    seed_if_empty(eng)          # creates tables and loads sample data only if the DB is empty
    return eng


@contextmanager
def db():
    s = make_session_factory(get_engine())()
    try:
        yield s
    finally:
        s.close()


@contextmanager
def sandbox(n: int):
    eng = sandbox_engine(n)
    s = make_session_factory(eng)()
    try:
        yield s
    finally:
        s.close()
        eng.dispose()


def show_html(doc: str, height: int) -> None:
    """Embed a self-contained HTML document (our own PyVis output). st.iframe replaces the deprecated components.html."""
    if hasattr(st, "iframe"):
        st.iframe(doc, height=height)
    else:  # older Streamlit versions
        import streamlit.components.v1 as components
        components.html(doc, height=height)


def pill(text: str, color: str) -> str:
    return f'<span class="mm-pill" style="background:{color}">{html.escape(str(text))}</span>'


def dec_pill(d: str) -> str:
    return pill(d, DEC_COLORS.get(d, "#64748b"))


def status_pill(s_: str) -> str:
    return pill(s_, STATUS_PILL.get(s_, "#64748b"))


def flash(kind: str, msg: str):
    st.session_state.setdefault("flash", []).append((kind, msg))


def show_flash():
    for kind, msg in st.session_state.pop("flash", []):
        {"success": st.success, "error": st.error, "warning": st.warning}.get(kind, st.info)(msg)


def mem_df(mems) -> pd.DataFrame:
    return pd.DataFrame([{
        "ID": m.id, "Entity": m.entity, "Attribute": m.attribute, "Value": m.value, "Context": m.context,
        "Status": m.status, "Confidence": m.confidence, "Verification": m.verification_status,
        "Valid from": m.valid_from, "Valid until": m.valid_until, "Source": m.source.name, "Version": m.version,
        "Created": m.created_at.strftime("%Y-%m-%d %H:%M")} for m in mems])


CONF_COL = st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.2f")


def mem_card(m: Memory | None, title: str = "", text: str = "") -> str:
    if m is None:
        return (f'<div class="mm-card"><div class="mm-muted">{html.escape(title)}</div>'
                f'<div class="mm-val">{html.escape(text) or "(none)"}</div></div>')
    return (f'<div class="mm-card"><div class="mm-muted">{html.escape(title)} #{m.id}</div>'
            f'<div class="mm-val">{html.escape(m.value)}</div>'
            f'<div class="mm-muted">{html.escape(m.entity)} &middot; {html.escape(m.attribute)} &middot; context: {html.escape(m.context)}</div>'
            f'<div style="margin-top:6px">{status_pill(m.status)}{pill("conf " + format(m.confidence, ".2f"), "#475569")}'
            f'{pill(m.verification_status, "#4c1d95")}</div>'
            f'<div class="mm-muted" style="margin-top:6px">valid {m.valid_from} &rarr; {m.valid_until or "open"} &middot; '
            f'source: {html.escape(m.source.name)}</div>'
            f'<div class="mm-muted">original: &ldquo;{html.escape(m.original_text)}&rdquo;</div></div>')


def decision_card(r, s, expected: str | None = None):
    cls = {"REJECT": "bad", "REVIEW_REQUIRED": "warn"}.get(r.decision, "good")
    exp = ""
    if expected:
        exp = pill("PASS - matches expected " + expected, "#15803d") if r.decision == expected \
            else pill(f"FAIL - expected {expected}", "#b91c1c")
    st.markdown(
        f'<div class="mm-card {cls}">{dec_pill(r.decision)}{pill(r.rule_id, "#334155")}{exp}'
        f'<div class="mm-muted" style="margin-top:8px">Input: &ldquo;{html.escape(r.input_text)}&rdquo;</div>'
        f'<div style="margin-top:6px">{html.escape(r.reason)}</div>'
        f'<div class="mm-muted" style="margin-top:6px">decision confidence {r.confidence:.2f} &middot; '
        f'resulting memory status: {r.memory_status or "-"}'
        f'{" &middot; memory #" + str(r.memory_id) if r.memory_id else ""}'
        f'{" &middot; compared with " + ", ".join("#" + str(i) for i in r.existing_ids) if r.existing_ids else ""}</div></div>',
        unsafe_allow_html=True)
    if r.parsed:
        p = r.parsed
        st.caption(f"Parsed (rule-based grammar '{p.pattern}'): entity=**{p.entity}** · attribute=**{p.attribute}** · value=**{p.value}** · "
                   f"context=**{p.context}** · update-wording={p.is_update} · correction={p.is_correction} · hedged={p.hedged}")
    if r.relationships:
        st.caption("Relationships created: " + ", ".join(f"#{a} -{t}-> #{b}" for t, a, b in r.relationships))


# ------------------------------------------------------------------ shared conflict UI
def conflict_card(s, ev: ConflictEvent, key: str, resolvable: bool = True, on_done=None):
    cols = st.columns(2)
    cols[0].markdown(mem_card(ev.existing, "Existing memory", "(no existing memory - low-confidence input)" if ev.existing is None else ""),
                     unsafe_allow_html=True)
    cols[1].markdown(mem_card(ev.incoming, "Incoming memory", ev.incoming_text), unsafe_allow_html=True)
    st.markdown(f'{pill(ev.conflict_type, "#7c3aed")}{pill(ev.resolution_status, "#f59e0b" if ev.resolution_status == "OPEN" else "#15803d")}'
                f'<span class="mm-muted">detected {ev.detected_at:%Y-%m-%d %H:%M} &middot; confidence {ev.confidence:.2f}</span>',
                unsafe_allow_html=True)
    st.markdown(f"**Detection explanation:** {ev.explanation}")
    st.markdown(f"**Recommended action:** {ev.recommended_action}")
    if ev.resolution_status != "OPEN":
        st.caption(f"Resolution: {ev.resolution_note} ({ev.resolved_at:%Y-%m-%d %H:%M})" if ev.resolved_at else ev.resolution_note)
        return
    if not resolvable:
        return
    note = st.text_input("Reviewer note (optional)", key=f"{key}_note")
    c1, c2, c3, _ = st.columns([1, 1, 1, 3])
    for col, act, label, kind in ((c1, "APPROVE", "Approve incoming", "primary"), (c2, "REJECT", "Reject incoming", "secondary"),
                                  (c3, "KEEP_BOTH", "Keep both", "secondary")):
        if col.button(label, key=f"{key}_{act}", type=kind, width="stretch"):
            try:
                MemoryEngine(s).resolve_conflict(ev.id, act, note)
                flash("success", f"Conflict #{ev.id}: {label.lower()} - recorded in the decision log.")
                if on_done:
                    on_done()
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))


# ================================================================== PAGE 1: DASHBOARD
def page_dashboard():
    st.title("Dashboard")
    st.caption("Live metrics computed from the SQLite database (no cached or hard-coded numbers).")
    with db() as s:
        refresh_statuses(s)
        mems = list(s.scalars(select(Memory).where(Memory.status != "DELETED")))
        total = len(mems)
        active = sum(m.status == "ACTIVE" for m in mems)
        hist = sum(m.status in HISTORICAL_STATUSES for m in mems)
        n_conf = s.scalar(select(func.count(ConflictEvent.id))) or 0
        pending = sum(m.status == "PENDING_REVIEW" for m in mems)
        considered = [m.confidence for m in mems if m.status not in ("REJECTED",)]
        avg = sum(considered) / len(considered) if considered else 0.0
        cols = st.columns(6)
        for c, (lbl, val) in zip(cols, [("Total memories", total), ("Active", active), ("Historical", hist),
                                        ("Detected conflicts", n_conf), ("Pending reviews", pending),
                                        ("Avg confidence", f"{avg:.2f}")]):
            c.metric(lbl, val)
        if total == 0:
            st.info("The memory store is empty. Add a memory in the Memory Explorer or load the sample data in the Demonstration Lab.")
            return
        c1, c2, c3 = st.columns(3)
        dec = pd.DataFrame(s.execute(select(DecisionLog.decision, func.count()).group_by(DecisionLog.decision)).all(),
                           columns=["decision", "count"])
        stat = pd.DataFrame(s.execute(select(Memory.status, func.count()).where(Memory.status != "DELETED").group_by(Memory.status)).all(),
                            columns=["status", "count"])
        with c1:
            st.subheader("Decisions by outcome")
            st.altair_chart(alt.Chart(dec).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                x=alt.X("decision:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-30)), y=alt.Y("count:Q", title=None),
                color=alt.Color("decision:N", legend=None, scale=alt.Scale(domain=list(DEC_COLORS), range=list(DEC_COLORS.values()))),
                tooltip=["decision", "count"]).properties(height=260), width="stretch")
        with c2:
            st.subheader("Memories by status")
            st.altair_chart(alt.Chart(stat).mark_arc(innerRadius=60).encode(
                theta="count:Q", color=alt.Color("status:N", scale=alt.Scale(domain=list(STATUS_PILL), range=list(STATUS_PILL.values())),
                                                 legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["status", "count"]).properties(height=260), width="stretch")
        with c3:
            st.subheader("Confidence distribution")
            cdf = pd.DataFrame({"confidence": considered})
            st.altair_chart(alt.Chart(cdf).mark_bar(color="#6366f1", cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("confidence:Q", bin=alt.Bin(step=0.1, extent=[0, 1]), title="confidence"), y=alt.Y("count()", title=None),
                tooltip=["count()"]).properties(height=260), width="stretch")
        c1, c2 = st.columns([1, 1])
        with c1:
            st.subheader("Conflict statistics")
            cdf = pd.DataFrame(s.execute(select(ConflictEvent.conflict_type, ConflictEvent.resolution_status, func.count())
                                         .group_by(ConflictEvent.conflict_type, ConflictEvent.resolution_status)).all(),
                               columns=["conflict_type", "resolution", "count"])
            if cdf.empty:
                st.info("No conflicts detected yet.")
            else:
                st.altair_chart(alt.Chart(cdf).mark_bar().encode(
                    y=alt.Y("conflict_type:N", title=None, sort="-x"), x=alt.X("count:Q", title=None),
                    color=alt.Color("resolution:N", scale=alt.Scale(domain=["OPEN", "RESOLVED", "AUTO_RESOLVED"],
                                                                     range=["#f59e0b", "#22c55e", "#6366f1"]),
                                    legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["conflict_type", "resolution", "count"]).properties(height=240), width="stretch")
        with c2:
            st.subheader("Memories per entity")
            edf = pd.DataFrame(s.execute(select(Memory.entity, func.count()).where(Memory.status != "DELETED").group_by(Memory.entity)
                                         .order_by(func.count().desc()).limit(12)).all(), columns=["entity", "memories"])
            st.altair_chart(alt.Chart(edf).mark_bar(color="#3b82f6", cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
                y=alt.Y("entity:N", sort="-x", title=None), x=alt.X("memories:Q", title=None), tooltip=["entity", "memories"])
                            .properties(height=240), width="stretch")
        st.subheader("Recent memory activity")
        logs = s.scalars(select(DecisionLog).order_by(DecisionLog.timestamp.desc(), DecisionLog.id.desc()).limit(15)).all()
        st.dataframe(pd.DataFrame([{
            "Time": l.timestamp.strftime("%Y-%m-%d %H:%M:%S"), "Decision": l.decision, "Rule": l.rule_id, "By": l.decided_by,
            "Incoming": l.incoming_text[:70], "Existing #": l.existing_memory_id, "Conf": l.confidence, "Reason": l.reason[:140]}
            for l in logs]), hide_index=True, width="stretch", column_config={"Conf": st.column_config.NumberColumn(format="%.2f")})


# ================================================================== PAGE 2: MEMORY EXPLORER
def page_explorer():
    st.title("Memory Explorer")
    show_flash()
    t1, t2, t3 = st.tabs(["Browse & inspect", "Add memory", "Import JSON"])
    with t1:
        explorer_browse()
    with t2:
        explorer_add()
    with t3:
        explorer_import()


def explorer_browse():
    with db() as s:
        refresh_statuses(s)
        mems = list(s.scalars(select(Memory).order_by(Memory.entity, Memory.attribute, Memory.valid_from)))
        if not mems:
            st.info("No memories yet. Use the **Add memory** tab.")
            return
        f1, f2, f3, f4, f5 = st.columns([2, 2, 2, 2, 2])
        text = f1.text_input("Search", placeholder="entity, value, original text ...")
        ents = f2.multiselect("Entity", sorted({m.entity for m in mems}))
        ctxs = f3.multiselect("Context", sorted({m.context for m in mems}))
        srcs = f4.multiselect("Source", sorted({m.source.name for m in mems}))
        stats = f5.multiselect("Status", list(STATUSES), default=[x for x in STATUSES if x != "DELETED"])
        valid_on = None
        if st.checkbox("Only memories valid on a specific date"):
            valid_on = st.date_input("Valid on", value=date.today())
        sel = [m for m in mems if (not ents or m.entity in ents) and (not ctxs or m.context in ctxs)
               and (not srcs or m.source.name in srcs) and (not stats or m.status in stats)
               and (not valid_on or (m.status in ("ACTIVE", "SUPERSEDED", "EXPIRED", "SCHEDULED") and m.valid_from <= valid_on
                                     and (m.valid_until is None or valid_on < m.valid_until)))
               and (not text or text.lower() in f"{m.entity} {m.attribute} {m.value} {m.context} {m.original_text}".lower())]
        st.caption(f"{len(sel)} of {len(mems)} memories - click a row to inspect it.")
        if not sel:
            st.warning("No memories match the current filters.")
            return
        df = mem_df(sel)
        ev = st.dataframe(df, hide_index=True, width="stretch", height=330, on_select="rerun", selection_mode="single-row",
                          key="mem_table", column_config={"Confidence": CONF_COL})
        rows = ev.selection.rows if ev and ev.selection else []
        if not rows:
            st.info("Select a row above to see details, provenance, history, relationships, and to edit or delete.")
            return
        m = s.get(Memory, int(df.iloc[rows[0]]["ID"]))
        memory_detail(s, m)


def memory_detail(s, m: Memory):
    st.divider()
    st.subheader(f"Memory #{m.id}: {m.entity} / {m.attribute}")
    c1, c2 = st.columns(2)
    c1.markdown(mem_card(m, "Memory"), unsafe_allow_html=True)
    c1.caption(f"Temporal state today: **{temporal_state(m)}** · version {m.version} · updated {m.updated_at:%Y-%m-%d %H:%M}"
               + (f" · reason: {m.status_reason}" if m.status_reason else ""))
    src = m.source
    c2.markdown(
        f'<div class="mm-card"><div class="mm-muted">Provenance</div><div class="mm-val">{html.escape(src.name)}</div>'
        f'<div class="mm-muted">Source ID {src.id} &middot; type {src.source_type} &middot; reliability {src.reliability:.2f} &middot; '
        f'source verification {src.verification_status}</div><div class="mm-muted">{html.escape(src.description)}</div>'
        f'<div style="margin-top:8px" class="mm-muted">Memory verification: <b>{m.verification_status}</b> &middot; ingested {m.created_at:%Y-%m-%d %H:%M:%S}</div>'
        f'<div class="mm-muted">Original input: &ldquo;{html.escape(m.original_text)}&rdquo;</div></div>', unsafe_allow_html=True)
    if m.verification_status in ("UNVERIFIED", "INFERRED"):
        st.caption(f"This memory is {m.verification_status.lower()} - it is not presented as a verified fact.")
    tv, tr, te, td = st.tabs(["Version history", "Relationships", "Edit", "Delete"])
    with tv:
        vers = s.scalars(select(MemoryVersion).where(MemoryVersion.memory_id == m.id).order_by(MemoryVersion.version)).all()
        rows = [{"Version": v.version, "Value": v.value, "Context": v.context, "Confidence": v.confidence, "Status": v.status,
                 "Valid from": v.valid_from, "Valid until": v.valid_until, "Changed at": v.changed_at.strftime("%Y-%m-%d %H:%M"),
                 "Why it changed": v.change_reason} for v in vers]
        rows.append({"Version": m.version, "Value": m.value, "Context": m.context, "Confidence": m.confidence, "Status": m.status,
                     "Valid from": m.valid_from, "Valid until": m.valid_until, "Changed at": m.updated_at.strftime("%Y-%m-%d %H:%M"),
                     "Why it changed": "(current version)"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={"Confidence": CONF_COL})
        same = s.scalars(select(Memory).where(Memory.entity_key == m.entity_key, Memory.attribute == m.attribute,
                                              Memory.status != "DELETED").order_by(Memory.valid_from)).all()
        if len(same) > 1:
            st.markdown("**Timeline of this entity/attribute (all memories)**")
            st.dataframe(mem_df(same)[["ID", "Value", "Context", "Status", "Valid from", "Valid until", "Source", "Confidence"]],
                         hide_index=True, width="stretch", column_config={"Confidence": CONF_COL})
    with tr:
        rels = s.scalars(select(MemoryRelationship).where((MemoryRelationship.from_memory_id == m.id) |
                                                          (MemoryRelationship.to_memory_id == m.id))).all()
        if rels:
            st.dataframe(pd.DataFrame([{"Relationship": r.rel_type, "From": f"#{r.from_memory_id} {r.from_memory.value}",
                                        "To": f"#{r.to_memory_id} {r.to_memory.value}", "Note": r.note,
                                        "Created": r.created_at.strftime("%Y-%m-%d %H:%M")} for r in rels]),
                         hide_index=True, width="stretch")
        else:
            st.info("No relationships yet.")
        others = s.scalars(select(Memory).where(Memory.id != m.id, Memory.status != "DELETED").order_by(Memory.entity, Memory.id)).all()
        with st.form(f"rel_form_{m.id}"):
            st.markdown("**Add relationship** (from this memory to another)")
            a, b, c = st.columns([2, 4, 3])
            rt = a.selectbox("Type", REL_TYPES, index=3)
            tgt = b.selectbox("Target memory", [o.id for o in others],
                              format_func=lambda i: next(f"#{o.id} {o.entity} / {o.attribute} = {o.value} [{o.status}]" for o in others if o.id == i))
            note = c.text_input("Note")
            if st.form_submit_button("Add relationship"):
                try:
                    MemoryEngine(s).add_relationship(m.id, tgt, rt, note)
                    flash("success", f"Added {rt}: #{m.id} -> #{tgt}")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    with te:
        with st.form(f"edit_{m.id}"):
            c1, c2, c3 = st.columns(3)
            ent = c1.text_input("Entity", m.entity)
            att = c2.text_input("Attribute", m.attribute)
            val = c3.text_input("Value", m.value)
            c1, c2, c3 = st.columns(3)
            ctx = c1.text_input("Context", m.context)
            conf = c2.slider("Confidence", 0.0, 1.0, float(m.confidence), 0.01)
            vf = c3.date_input("Valid from", m.valid_from)
            c1, c2 = st.columns([1, 2])
            has_end = c1.checkbox("Has end date", value=m.valid_until is not None)
            vu = c1.date_input("Valid until", m.valid_until or date.today())
            why = c2.text_input("Reason for edit", "Manual edit")
            if st.form_submit_button("Save changes (previous version is preserved)"):
                try:
                    MemoryEngine(s).update_memory(m.id, why, entity=ent, attribute=att, value=val, context=ctx,
                                                  confidence=conf, valid_from=vf, valid_until=vu if has_end else None)
                    flash("success", f"Memory #{m.id} updated; previous version stored in history.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    with td:
        st.warning("Deleting hides the memory from retrieval, graph and metrics. For auditability the row and its version history are "
                   "retained in the database (soft delete).")
        sure = st.checkbox("I confirm I want to delete this memory", key=f"del_ok_{m.id}")
        if st.button("Delete memory", type="primary", disabled=not sure, key=f"del_{m.id}"):
            MemoryEngine(s).delete_memory(m.id)
            flash("success", f"Memory #{m.id} deleted (soft).")
            st.rerun()


def explorer_add():
    with db() as s:
        eng = MemoryEngine(s)
        sources = list(s.scalars(select(Source).order_by(Source.name)))
        names = [x.name for x in sources]
        mode = st.radio("Input mode", ["Natural-language statement", "Structured form"], horizontal=True)
        c1, c2 = st.columns([3, 2])
        with c1:
            if mode == "Natural-language statement":
                stmt = st.text_input("Statement", placeholder="Server A migrated to Python 3.12", key="add_stmt")
                st.caption("Parsed by a small regex grammar (not an LLM). Examples: 'Server A uses Python 3.12' · "
                           "'Production server uses Python 3.12' · 'Project Alpha has a deadline of December 20' · "
                           "'Correction: Project Alpha's deadline is December 22' · 'Alice Chen is a Senior Engineer'")
                if stmt:
                    try:
                        p = parse_statement(stmt)
                        st.success(f"Parsed -> entity **{p.entity}**, attribute **{p.attribute}**, value **{p.value}**, context **{p.context}**"
                                   f"{' - update wording' if p.is_update else ''}{' - correction' if p.is_correction else ''}"
                                   f"{' - hedged (confidence will be reduced)' if p.hedged else ''}")
                    except ParseError as exc:
                        st.warning(str(exc))
            else:
                a, b, c = st.columns(3)
                f_ent = a.text_input("Entity", key="f_ent")
                f_attr = b.text_input("Attribute", key="f_attr")
                f_val = c.text_input("Value", key="f_val")
                a, b = st.columns(2)
                f_ctx = a.text_input("Context", "general", key="f_ctx")
                f_upd = b.checkbox("This is an update of an existing fact", key="f_upd")
                f_cor = b.checkbox("This is a correction of an existing fact", key="f_cor")
        with c2:
            src_name = st.selectbox("Source", names, index=names.index("User Input") if "User Input" in names else 0) if names else None
            use_vf = st.checkbox("Set valid-from date (default: today)")
            vf = st.date_input("Valid from", date.today(), disabled=not use_vf)
            use_vu = st.checkbox("Set valid-until date")
            vu = st.date_input("Valid until", date.today(), disabled=not use_vu)
            use_conf = st.checkbox("Override confidence (default: source reliability, reduced if hedged)")
            conf = st.slider("Confidence", 0.0, 1.0, 0.8, 0.01, disabled=not use_conf)
        with st.expander("Create a new source"):
            n1, n2, n3, n4 = st.columns([3, 2, 1, 2])
            ns_name = n1.text_input("Name", key="ns_name")
            ns_type = n2.selectbox("Type", SOURCE_TYPES, key="ns_type")
            ns_rel = n3.number_input("Reliability", 0.0, 1.0, 0.7, 0.05, key="ns_rel")
            ns_ver = n4.selectbox("Verification", VERIFICATION[:3], key="ns_ver")
            ns_desc = st.text_input("Description", key="ns_desc")
            if st.button("Create source"):
                if ns_name.strip():
                    eng.get_or_create_source(ns_name.strip(), ns_type, ns_desc, ns_rel, ns_ver)
                    flash("success", f"Source '{ns_name}' created.")
                    st.rerun()
                else:
                    st.error("Source name is required.")
        if st.button("Submit to memory engine", type="primary"):
            kw = dict(source=src_name, valid_from=vf if use_vf else None, valid_until=vu if use_vu else None,
                      confidence=conf if use_conf else None)
            if mode == "Natural-language statement":
                res = eng.ingest_text(st.session_state.get("add_stmt", ""), **kw)
            else:
                res = eng.ingest_structured(f_ent, f_attr, f_val, f_ctx, source=src_name, original_text=f"{f_ent} | {f_attr} = {f_val}",
                                            confidence=kw["confidence"], valid_from=kw["valid_from"], valid_until=kw["valid_until"],
                                            is_update=f_upd, is_correction=f_cor)
            st.session_state["last_add"] = res
        res = st.session_state.get("last_add")
        if res:
            st.subheader("Engine decision")
            decision_card(res, s)
            if res.decision == "REVIEW_REQUIRED":
                st.info("This item needs a human decision - open the **Conflict Center**.")


def explorer_import():
    st.markdown("Import memories from JSON. Each item is either `{\"text\": \"...\"}` (parsed by the rule-based grammar) or structured "
                "(`entity`, `attribute`, `value`, optional `context`, `confidence`, `valid_from`, `valid_until`, `is_update`, `is_correction`).")
    sample = Path(__file__).with_name("sample_import.json")
    if sample.exists():
        st.download_button("Download sample_import.json", sample.read_text(), "sample_import.json", "application/json")
    up = st.file_uploader("JSON file", type=["json"])
    raw = st.text_area("...or paste JSON", height=140, value="")
    c1, c2, c3 = st.columns(3)
    sname = c1.text_input("Source name", "Imported JSON")
    rel = c2.slider("Source reliability", 0.0, 1.0, 0.9, 0.05)
    ver = c3.selectbox("Source verification", VERIFICATION[:3], index=1)
    if st.button("Import", type="primary"):
        try:
            data = json.loads(up.getvalue().decode("utf-8") if up else raw)
            if isinstance(data, dict):
                data = data.get("memories", [data])
            if not isinstance(data, list):
                raise ValueError("JSON must be a list of items")
        except (ValueError, UnicodeDecodeError) as exc:
            st.error(f"Could not read JSON: {exc}")
            return
        with db() as s:
            results = MemoryEngine(s).import_json(data, sname, rel, ver)
        st.dataframe(pd.DataFrame([{"Input": r.input_text[:80], "Decision": r.decision, "Rule": r.rule_id,
                                    "Memory #": r.memory_id, "Reason": r.reason[:120]} for r in results]),
                     hide_index=True, width="stretch")


# ================================================================== PAGE 3: CONFLICT CENTER
def page_conflicts():
    st.title("Conflict Center")
    show_flash()
    with db() as s:
        refresh_statuses(s)
        evs = list(s.scalars(select(ConflictEvent).order_by(ConflictEvent.detected_at.desc(), ConflictEvent.id.desc())))
        open_ = [e for e in evs if e.resolution_status == "OPEN"]
        c = st.columns(4)
        c[0].metric("Detected conflicts", len(evs))
        c[1].metric("Awaiting human review", len(open_))
        c[2].metric("Resolved by a human", sum(e.resolution_status == "RESOLVED" for e in evs))
        c[3].metric("Auto-resolved by rules", sum(e.resolution_status == "AUTO_RESOLVED" for e in evs))
        t1, t2 = st.tabs([f"Open reviews ({len(open_)})", "Resolved & auto-resolved"])
        with t1:
            if not open_:
                st.success("Nothing needs review. Contradictory or low-confidence input will appear here.")
            for e in open_:
                ex = f"{e.existing.entity} / {e.existing.attribute}" if e.existing else (e.incoming.entity + " / " + e.incoming.attribute)
                with st.expander(f"Conflict #{e.id} - {e.conflict_type} - {ex}", expanded=len(open_) <= 3):
                    conflict_card(s, e, f"cc{e.id}")
        with t2:
            done = [e for e in evs if e.resolution_status != "OPEN"]
            kinds = sorted({e.conflict_type for e in done})
            pick = st.multiselect("Conflict type", kinds, default=kinds)
            done = [e for e in done if e.conflict_type in pick]
            if not done:
                st.info("No resolved conflicts yet.")
            else:
                st.dataframe(pd.DataFrame([{
                    "Conflict": e.id, "Type": e.conflict_type, "Status": e.resolution_status,
                    "Existing": f"#{e.existing_memory_id} {e.existing.value}" if e.existing else "-",
                    "Incoming": f"#{e.incoming_memory_id} {e.incoming.value}" if e.incoming else e.incoming_text[:60],
                    "Explanation": e.explanation[:160], "Resolution": e.resolution_note,
                    "Detected": e.detected_at.strftime("%Y-%m-%d %H:%M")} for e in done]), hide_index=True, width="stretch")
        st.subheader("Decision log")
        logs = s.scalars(select(DecisionLog).order_by(DecisionLog.id.desc()).limit(200)).all()
        st.dataframe(pd.DataFrame([{
            "Time": l.timestamp.strftime("%Y-%m-%d %H:%M:%S"), "Decision": l.decision, "Rule": l.rule_id, "By": l.decided_by,
            "Incoming #": l.incoming_memory_id, "Existing #": l.existing_memory_id, "Confidence": l.confidence,
            "Source": s.get(Source, l.source_id).name if l.source_id else "-", "Input": l.incoming_text[:70], "Reason": l.reason}
            for l in logs]), hide_index=True, width="stretch", column_config={"Confidence": CONF_COL})


# ================================================================== PAGE 4: GRAPH
def legend_html() -> str:
    items = "".join(f'<span><span class="mm-dot" style="background:{c}"></span>{n}</span>' for n, c in
                    [("Entity", ENTITY_COLOR)] + [(k.title().replace("_", " "), v) for k, v in STATUS_COLOR.items()])
    rels = "".join(f'<span><span class="mm-dot" style="background:{c};border-radius:2px;width:18px;height:4px;vertical-align:middle"></span>{k}</span>'
                   for k, (c, _, _) in REL_STYLE.items())
    return f'<div class="mm-legend">{items}<br>{rels}</div>'


def page_graph():
    st.title("Memory Graph")
    st.caption("Built on every render from the `memories` and `memory_relationships` tables - edit memories or relationships and the graph changes.")
    with db() as s:
        refresh_statuses(s)
        ents = sorted({m.entity for m in s.scalars(select(Memory).where(Memory.status != "DELETED"))})
        c1, c2, c3 = st.columns(3)
        pick_e = c1.multiselect("Entities (empty = all)", ents)
        pick_s = c2.multiselect("Memory status", list(STATUS_COLOR), default=list(STATUS_COLOR))
        pick_r = c3.multiselect("Relationship types", list(REL_TYPES), default=list(REL_TYPES))
        g = build_nx(s, pick_s, pick_r, [e.lower() for e in pick_e] or None)
        if g.number_of_nodes() == 0:
            st.info("Nothing to draw with the current filters.")
            return
        stt = graph_stats(g)
        m = st.columns(5)
        m[0].metric("Entities", stt["entities"])
        m[1].metric("Memory nodes", stt["memories"])
        m[2].metric("Relationships", stt["relationships"])
        m[3].metric("Longest supersession chain", stt["longest_supersession_chain"])
        m[4].metric("Connected components", stt["connected_components"])
        st.markdown(legend_html(), unsafe_allow_html=True)
        show_html(render_html(g), 670)
        st.caption("Relationships by type: " + " · ".join(f"{k}: {v}" for k, v in stt["by_type"].items()))
        with st.expander("Relationship table (from SQLite)"):
            rels = s.scalars(select(MemoryRelationship).order_by(MemoryRelationship.rel_type, MemoryRelationship.id)).all()
            st.dataframe(pd.DataFrame([{"Type": r.rel_type, "From": f"#{r.from_memory_id} {r.from_memory.entity}: {r.from_memory.value}",
                                        "To": f"#{r.to_memory_id} {r.to_memory.entity}: {r.to_memory.value}", "Note": r.note} for r in rels]),
                         hide_index=True, width="stretch")


# ================================================================== PAGE 5: QUERY
EXAMPLES = ["What programming language does Server A currently use?", "What version did Server A use in January?",
            "Which memories contradict each other?", "Show all historical information about Server A",
            "Which memories have low confidence?", "Which facts came from Monitoring Agent?",
            "What is the deadline of Project Alpha?", "What operating system does Server B use?",
            "What is the production server's programming language?", "What is the CEO's favourite colour?"]


def page_query():
    st.title("Query Interface")
    st.caption("Retrieval = rule-based entity/attribute/context/time matching + local TF-IDF similarity. Answers are assembled only from stored "
               "records; if the evidence is missing the system says it cannot answer reliably.")
    st.session_state.setdefault("q_text", "")
    cols = st.columns(5)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 5].button(ex, key=f"ex{i}", width="stretch"):
            st.session_state["q_text"] = ex
    q = st.text_input("Ask a question", key="q_text", placeholder="What version did Server A use in January?")
    if not q.strip():
        st.info("Type a question or click an example above.")
        return
    with db() as s:
        refresh_statuses(s)
        r = RetrievalEngine(s).ask(q)
        cls = "good" if r.answerable else "warn"
        st.markdown(f'<div class="mm-card {cls}"><div class="mm-muted">Retrieved answer &middot; intent: {r.intent}'
                    f'{" &middot; as of " + str(r.as_of) if r.as_of else ""}{" &middot; window " + str(r.window[0]) + " .. " + str(r.window[1]) if r.window else ""}'
                    f'{" &middot; min confidence " + format(r.confidence, ".2f") if r.confidence is not None else ""}</div>'
                    f'<div style="margin-top:8px;white-space:pre-wrap">{html.escape(r.answer)}</div></div>', unsafe_allow_html=True)
        if not r.answerable:
            st.warning("The system is declining to answer rather than guess.")
        st.subheader("Retrieval explanation")
        for step in r.explanation:
            st.markdown(f"- {step}")
        if not r.explanation:
            st.caption("No reasoning steps recorded.")
        if r.results:
            st.subheader("Supporting memories")
            rows = [{"ID": x.memory.id, "Entity": x.memory.entity, "Attribute": x.memory.attribute, "Value": x.memory.value,
                     "Context": x.memory.context, "Confidence": x.memory.confidence, "Status": x.memory.status,
                     "Valid from": x.memory.valid_from, "Valid until": x.memory.valid_until,
                     "Source": x.memory.source.name, "Source type": x.memory.source.source_type,
                     "Verification": x.memory.verification_status, "Original input": x.memory.original_text,
                     "Why retrieved": "; ".join(x.reasons)} for x in r.results]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={"Confidence": CONF_COL})


# ================================================================== PAGE 6: DEMO LAB
def page_demo():
    st.title("Demonstration Lab")
    show_flash()
    st.caption("Every scenario below is executed by the real memory engine in its own sandbox database "
               "(`data/sandbox_scenario_N.db`) - results are computed, never hard-coded. Your main data is untouched.")
    with st.expander("Main demonstration dataset", expanded=False):
        with db() as s:
            from seed_data import seed_stats
            st.write(seed_stats(s))
        st.caption("Rebuilds the main database from scratch by running the sample statements through the engine. "
                   "This erases memories you added yourself.")
        ok = st.checkbox("I understand this resets the main database")
        if st.button("Reset demonstration dataset", disabled=not ok):
            seed_database(get_engine(), reset=True)
            flash("success", "Main database reset and reloaded with the demonstration dataset.")
            st.rerun()
    scs = scenarios()
    tabs = st.tabs([f"{sc['id']}. {sc['title']}" for sc in scs])
    for tab, sc in zip(tabs, scs):
        with tab:
            scenario_panel(sc)


def scenario_panel(sc: dict):
    n = sc["id"]
    st.markdown(f"**{sc['description']}**")
    st.dataframe(pd.DataFrame([{"Step": i + 1, "Input": x["text"], "Effective date": x["when"], "Expected decision": x["expect"]}
                               for i, x in enumerate(sc["steps"])]), hide_index=True, width="stretch")
    b1, b2, _ = st.columns([1, 1, 5])
    key = f"scn{n}"
    if b1.button("Run scenario", key=f"run{n}", type="primary", width="stretch"):
        st.session_state[key] = run_scenario(n)
    if b2.button("Reset", key=f"rst{n}", width="stretch"):
        reset_scenario(n)
        st.session_state.pop(key, None)
        st.rerun()
    out = st.session_state.get(key)
    if not out:
        st.info("Press **Run scenario** to execute these inputs through the engine.")
        return
    st.markdown(f"#### Result: {'ALL CHECKS PASSED' if out['all_passed'] else 'SOME CHECKS FAILED'}")
    with sandbox(n) as s:
        for i, st_ in enumerate(out["steps"]):
            st.markdown(f"**Step {i + 1}** - {st_['when']}")
            decision_card(st_["result"], s, st_["expected"])
        st.markdown("**Retrieval checks (temporal / confidence queries run on the sandbox)**")
        st.dataframe(pd.DataFrame([{"Question": q["question"], "Answer": q["answer"].replace("\n", " | ")[:160],
                                    "Check": "PASS" if q["ok"] else "FAIL"} for q in out["queries"]]), hide_index=True, width="stretch")
        st.markdown("**State assertions on the database**")
        for a in out["assertions"]:
            st.markdown(f"{'PASS' if a['ok'] else 'FAIL'} - {a['check']}")
        st.markdown("**Resulting memory records**")
        mems = list(s.scalars(select(Memory).order_by(Memory.id)))
        st.dataframe(mem_df(mems), hide_index=True, width="stretch", column_config={"Confidence": CONF_COL})
        rels = s.scalars(select(MemoryRelationship)).all()
        if rels:
            st.dataframe(pd.DataFrame([{"Relationship": r.rel_type, "From": f"#{r.from_memory_id} {r.from_memory.value}",
                                        "To": f"#{r.to_memory_id} {r.to_memory.value}"} for r in rels]), hide_index=True, width="stretch")
        open_ev = list(s.scalars(select(ConflictEvent).where(ConflictEvent.resolution_status == "OPEN")))
        if open_ev:
            st.markdown("**Human resolution** (this changes only the sandbox)")
            for e in open_ev:
                conflict_card(s, e, f"demo{n}_{e.id}")
        elif n in (3, 5):
            st.success("The review item was resolved by a human; see the decision log below.")
        logs = s.scalars(select(DecisionLog).order_by(DecisionLog.id)).all()
        st.markdown("**Decision log**")
        st.dataframe(pd.DataFrame([{"Decision": l.decision, "Rule": l.rule_id, "By": l.decided_by, "Incoming #": l.incoming_memory_id,
                                    "Existing #": l.existing_memory_id, "Confidence": l.confidence, "Reason": l.reason} for l in logs]),
                     hide_index=True, width="stretch", column_config={"Confidence": CONF_COL})
        st.markdown("**Updated memory graph**")
        g = build_nx(s)
        if g.number_of_nodes():
            show_html(render_html(g, "460px"), 480)


# ================================================================== NAVIGATION
PAGES = {"Dashboard": page_dashboard, "Memory Explorer": page_explorer, "Conflict Center": page_conflicts,
         "Memory Graph": page_graph, "Query Interface": page_query, "Demonstration Lab": page_demo}


def main():
    get_engine()
    st.sidebar.markdown('<div class="mm-brand">MemoryMesh</div>', unsafe_allow_html=True)
    st.sidebar.caption("Conflict-aware long-term AI memory \u00b7 SNH-AI-03")
    page = st.sidebar.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.sidebar.divider()
    with db() as s:
        n_open = s.scalar(select(func.count(ConflictEvent.id)).where(ConflictEvent.resolution_status == "OPEN")) or 0
        n_mem = s.scalar(select(func.count(Memory.id)).where(Memory.status != "DELETED")) or 0
    st.sidebar.markdown(f"{n_mem} memories \u00b7 {n_open} pending review")
    st.sidebar.caption("Rule-based decision engine \u00b7 local TF-IDF similarity \u00b7 no LLM \u00b7 no API keys \u00b7 works offline")
    PAGES[page]()


main()

"""MemoryMesh decision engine.

Everything here is deterministic, rule-based Python. No LLM, no embeddings, no randomness.

Pipeline for every incoming statement:
  1. parse   (regex grammar -> entity / attribute / value / context / flags)       [rule-based]
  2. validate                                                                      [rule-based]
  3. score   confidence = source reliability x hedging penalty                     [formula]
  4. compare against existing memories with the same entity + attribute            [rules R1..R7]
  5. decide  ADD | REPLACE | MODIFY | COEXIST | REJECT | REVIEW_REQUIRED
  6. persist memory, relationships, conflict events and decision logs
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from database import (DECISIONS, REL_TYPES, SOURCE_TYPES, TRUSTED_STATUSES, VERIFICATION, ConflictEvent,
                      DecisionLog, Memory, MemoryRelationship, MemoryVersion, Source)
from temporal_engine import overlaps

# ---- tunable, documented constants ---------------------------------------------------------
LOW_CONFIDENCE_THRESHOLD = 0.50   # below this a memory is never auto-accepted
HEDGE_PENALTY = 0.50              # multiplier applied to confidence for hedged wording ("might", "possibly" ...)
WEAKER_SOURCE_MARGIN = 0.30       # incoming claiming an update but this much less confident -> human review
MAX_VALUE_LEN, MAX_ENTITY_LEN = 500, 200
DEFAULT_SOURCE = "User Input"

# Rule certainty values (how certain the rule itself is); decision confidence =
#   rule_certainty * (0.5 + 0.5 * incoming_confidence)
RULES = {
    "R0_VALIDATION": ("REJECT", 1.00, "Input violates a validation rule"),
    "R1_DUPLICATE": ("REJECT", 1.00, "Same entity, attribute, value and context with overlapping validity"),
    "R2_CONTEXT": ("COEXIST", 0.95, "Same entity and attribute but different context"),
    "R3_TEMPORAL": ("COEXIST", 0.95, "Validity periods do not overlap"),
    "R3B_BACKFILL": ("COEXIST", 0.90, "Older information; validity truncated where the newer fact begins"),
    "R4_CORRECTION": ("MODIFY", 0.90, "Explicit correction of the single matching current memory"),
    "R5A_UPDATE_LANGUAGE": ("REPLACE", 0.85, "Update wording (migrated/upgraded/now...) and incoming is not much weaker"),
    "R5B_NEWER_DATE": ("REPLACE", 0.75, "Explicit later valid-from date and incoming confidence >= existing"),
    "R6_CONTRADICTION": ("REVIEW_REQUIRED", 0.90, "Incompatible values, same context, overlapping validity, no evidence of update"),
    "R6B_WEAK_UPDATE": ("REVIEW_REQUIRED", 0.90, "Claims an update but is much less trustworthy than the existing memory"),
    "R6C_TEMPORAL": ("REVIEW_REQUIRED", 0.90, "Update wording but the valid-from date predates the existing memory"),
    "R6D_PENDING": ("REVIEW_REQUIRED", 0.90, "Conflicts with a memory that is itself awaiting review"),
    "R6E_AMBIGUOUS": ("REVIEW_REQUIRED", 0.85, "Correction matches more than one current memory"),
    "R7_LOW_CONFIDENCE": ("REVIEW_REQUIRED", 0.90, "Confidence below threshold; must not become an established fact"),
    "R8_NEW": ("ADD", 1.00, "No existing memory for this entity and attribute"),
}


# ---- normalisation helpers -----------------------------------------------------------------
def norm_entity_key(e: str) -> str:
    e = re.sub(r"\s+", " ", (e or "").strip().lower())
    return re.sub(r"^(the)\s+", "", e)


def norm_attr(a: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (a or "").strip().lower()).strip("_")


def norm_context(c: Optional[str]) -> str:
    c = re.sub(r"\s+", " ", (c or "").strip().lower())
    return {"prod": "production", "dev": "development", "stage": "staging", "testing": "test"}.get(c, c) or "general"


def norm_value_key(v: str) -> str:
    v = (v or "").strip().lower()
    v = re.sub(r"\b(lts|version)\b", "", v)
    v = re.sub(r"[^a-z0-9.\s:/+#-]", "", v)
    return re.sub(r"\s+", " ", v).strip(" .")


def display_entity(e: str) -> str:
    e = re.sub(r"\s+", " ", e.strip())
    return e[:1].upper() + e[1:] if e.islower() else e


# ---- rule-based statement parser -----------------------------------------------------------
class ParseError(ValueError):
    pass


@dataclass
class ParsedStatement:
    entity: str
    attribute: str
    value: str
    context: str = "general"
    is_update: bool = False
    is_correction: bool = False
    hedged: bool = False
    pattern: str = ""


_CTX = r"production|prod|development|dev|staging|stage|testing|test|qa|uat"
_HEDGE_BE = re.compile(r"\b(?:might|may|could)\s+be\b", re.I)
_HEDGE_HAVE = re.compile(r"\b(?:might|may|could)\s+have\s+been\b", re.I)
_HEDGE_WORDS = re.compile(
    r"\b(?:maybe|possibly|perhaps|probably|presumably|reportedly|allegedly|apparently|supposedly|unconfirmed|"
    r"i think|i believe|not sure|might|could)\b\s*", re.I)
_CORRECTION = re.compile(r"^\s*(?:correction|correcting|actually|typo|amendment|to correct)\s*[:,\-]\s*", re.I)
_UPDATE_PREFIX = re.compile(r"^\s*(?:update|change|news)\s*[:\-]\s*", re.I)
_UPDATE_WORDS = re.compile(
    r"\b(?:migrated|upgraded|downgraded|moved|switched|changed|replaced|now|updated|promoted|no longer)\b", re.I)

_VALUE_LEXICON = [  # value -> attribute (a small, explicit, inspectable ontology)
    ("programming_language", r"\b(python|java|node(?:\.?js)?|golang|go|rust|ruby|php|typescript|kotlin|dotnet|\.net)\b"),
    ("operating_system", r"\b(ubuntu|debian|centos|rhel|red hat|fedora|alpine|windows server|amazon linux|macos)\b"),
    ("database", r"\b(postgres(?:ql)?|mysql|mariadb|mongodb|redis|sqlite|oracle|cassandra)\b"),
    ("web_server", r"\b(nginx|apache|caddy|haproxy|iis)\b"),
    ("container_runtime", r"\b(docker|kubernetes|k8s|podman)\b"),
    ("role", r"\b(engineer|manager|lead|director|analyst|developer|architect|administrator|admin|officer|intern|"
             r"designer|scientist)\b"),
]
_VERBS = (r"is now running|is running|is now using|is using|is now on|is now|now uses|now runs on|now runs|"
          r"has migrated to|was migrated to|migrated to|has been upgraded to|was upgraded to|upgraded to|"
          r"has been moved to|moved to|switched to|runs on|runs|uses|is on|running")
_P_HAS = re.compile(r"^(?P<e>.+?)\s+has\s+(?:an?\s+|the\s+)?(?P<a>[a-z][a-z ]*?)\s+of\s+(?P<v>.+)$")
_P_POSS = re.compile(r"^(?P<e>.+?)(?:'s|\u2019s)\s+(?P<a>[a-z][a-z ]*?)\s+(?:is|are|=|changed to|is now)\s+(?P<v>.+)$")
_P_VERB = re.compile(rf"^(?P<e>.+?)\s+(?:{_VERBS})\s+(?P<v>.+)$", re.I)
_P_ROLE = re.compile(r"^(?P<e>.+?)\s+(?:was promoted to|has been promoted to|promoted to|is now|became|is|was)\s+"
                     r"(?:the\s+|an?\s+)?(?P<v>[\w ]*?(?:engineer|manager|lead|director|analyst|developer|architect|"
                     r"administrator|admin|officer|intern|designer|scientist))$", re.I)
_P_ATTR_IS = re.compile(r"^(?P<e>.+?)\s+(?P<a>[a-z][a-z ]*?)\s+(?:is|are|=)\s+(?P<v>.+)$")


def _attr_from_value(value: str) -> Optional[str]:
    for attr, rx in _VALUE_LEXICON:
        if re.search(rx, value, re.I):
            return attr
    return None


def parse_statement(text: str) -> ParsedStatement:
    """Parse a simple English statement into a structured fact (regex grammar, not NLP/LLM)."""
    if not text or not text.strip():
        raise ParseError("Empty statement.")
    t = re.sub(r"\s+", " ", text.strip()).rstrip(".!;")
    is_correction = bool(_CORRECTION.match(t))
    t = _CORRECTION.sub("", t)
    is_update = bool(_UPDATE_PREFIX.match(t))
    t = _UPDATE_PREFIX.sub("", t)
    is_update = is_update or bool(_UPDATE_WORDS.search(t))
    # hedging -> confidence penalty (hedge words are removed before pattern matching)
    hedged = bool(_HEDGE_BE.search(t) or _HEDGE_HAVE.search(t) or _HEDGE_WORDS.search(t))
    t = _HEDGE_HAVE.sub("was", t)
    t = _HEDGE_BE.sub("is", t)
    t = _HEDGE_WORDS.sub("", t).strip()
    # context markers
    ctx = "general"
    m = re.match(rf"^in\s+(?P<c>{_CTX}),?\s+(?P<r>.+)$", t, re.I)
    if m:
        ctx, t = norm_context(m["c"]), m["r"]
    m = re.match(rf"^(?P<c>{_CTX})\s+(?P<r>.+)$", t, re.I)
    if m and ctx == "general":
        ctx, t = norm_context(m["c"]), m["r"]
    m = re.match(rf"^(?P<r>.+?)\s+(?:in|on|for)\s+(?P<c>{_CTX})$", t, re.I)
    if m and ctx == "general":
        ctx, t = norm_context(m["c"]), m["r"]

    for name, rx in (("has-of", _P_HAS), ("possessive", _P_POSS), ("verb", _P_VERB),
                     ("role", _P_ROLE), ("attribute-is", _P_ATTR_IS)):
        m = rx.match(t)
        if not m:
            continue
        entity, value = m["e"].strip(), m["v"].strip(" .,;\"'")
        if name in ("has-of", "possessive", "attribute-is"):
            attr = norm_attr(m["a"])
        elif name == "role":
            attr = "role"
        else:
            attr = _attr_from_value(value) or "technology"
        if entity and value and attr:
            return ParsedStatement(display_entity(entity), attr, value, ctx, is_update, is_correction, hedged, name)
    raise ParseError(
        "Could not understand the statement. Try forms like 'Server A uses Python 3.12', "
        "'Project Alpha has a deadline of December 20' or 'Database backup frequency is daily' "
        "- or use the structured form.")


# ---- result objects ------------------------------------------------------------------------
@dataclass
class Verdict:
    decision: str
    rule_id: str
    reason: str
    existing: Optional[Memory] = None
    conflict_type: str = ""
    kind: str = ""


@dataclass
class DecisionResult:
    decision: str
    rule_id: str
    reason: str
    confidence: float
    memory_id: Optional[int] = None
    existing_ids: list = field(default_factory=list)
    conflict_ids: list = field(default_factory=list)
    relationships: list = field(default_factory=list)   # (rel_type, from_id, to_id)
    comparisons: list = field(default_factory=list)     # per existing memory verdicts
    memory_status: str = ""
    parsed: Optional[ParsedStatement] = None
    input_text: str = ""

    @property
    def summary(self) -> str:
        return f"{self.decision}: {self.reason}"


_PRIORITY = {"REJECT": 0, "MODIFY": 1, "REVIEW_REQUIRED": 2, "REPLACE": 3, "COEXIST": 4, "ADD": 5}


class MemoryEngine:
    def __init__(self, session: Session, today: Optional[date] = None):
        self.s = session
        self.today = today or date.today()

    # ---------------------------------------------------------------- sources
    def get_or_create_source(self, name: str = DEFAULT_SOURCE, source_type: str = "user_input",
                             description: str = "", reliability: float = 0.85,
                             verification_status: str = "UNVERIFIED") -> Source:
        src = self.s.scalar(select(Source).where(Source.name == name))
        if src:
            return src
        if source_type not in SOURCE_TYPES:
            raise ValueError(f"Unknown source type {source_type!r}")
        if not 0 <= reliability <= 1:
            raise ValueError("Source reliability must be between 0 and 1")
        if verification_status not in VERIFICATION:
            raise ValueError(f"Unknown verification status {verification_status!r}")
        src = Source(name=name, source_type=source_type, description=description,
                     reliability=reliability, verification_status=verification_status)
        self.s.add(src)
        self.s.commit()
        return src

    def _resolve_source(self, source) -> Source:
        if isinstance(source, Source):
            return source
        if isinstance(source, int):
            src = self.s.get(Source, source)
            if not src:
                raise ValueError(f"Source id {source} does not exist")
            return src
        if isinstance(source, str) and source:
            src = self.s.scalar(select(Source).where(Source.name == source))
            if not src:
                raise ValueError(f"Source {source!r} does not exist")
            return src
        return self.get_or_create_source(DEFAULT_SOURCE, "user_input", "Facts typed in by a user", 0.85, "UNVERIFIED")

    # ---------------------------------------------------------------- public ingestion API
    def ingest_text(self, text: str, source=None, valid_from: Optional[date] = None,
                    valid_until: Optional[date] = None, context: Optional[str] = None,
                    confidence: Optional[float] = None) -> DecisionResult:
        src = self._resolve_source(source)
        try:
            p = parse_statement(text)
        except ParseError as exc:
            return self._reject_invalid([str(exc)], text, src, None)
        res = self.ingest_structured(
            p.entity, p.attribute, p.value, context=(context if context and norm_context(context) != "general" else p.context),
            source=src, original_text=text, confidence=confidence, valid_from=valid_from, valid_until=valid_until,
            is_update=p.is_update, is_correction=p.is_correction, hedged=p.hedged)
        res.parsed = p
        return res

    def ingest_structured(self, entity: str, attribute: str, value: str, context: str = "general", source=None,
                          original_text: Optional[str] = None, confidence: Optional[float] = None,
                          valid_from: Optional[date] = None, valid_until: Optional[date] = None,
                          is_update: bool = False, is_correction: bool = False, hedged: bool = False) -> DecisionResult:
        src = self._resolve_source(source)
        text = original_text or f"{entity} | {attribute} = {value}"
        errors = self._validate(entity, attribute, value, confidence, valid_from, valid_until)
        if errors:
            return self._reject_invalid(errors, text, src, None)

        vf_explicit = valid_from is not None
        conf = round(float(confidence), 2) if confidence is not None else \
            round(src.reliability * (HEDGE_PENALTY if hedged else 1.0), 2)
        verification = "UNVERIFIED" if hedged else src.verification_status
        inc = Memory(entity=display_entity(entity), entity_key=norm_entity_key(entity), attribute=norm_attr(attribute),
                     value=re.sub(r"\s+", " ", value.strip()), value_key=norm_value_key(value),
                     context=norm_context(context), original_text=text, source_id=src.id, confidence=conf,
                     verification_status=verification, valid_from=valid_from or self.today, valid_until=valid_until,
                     created_at=datetime.now(), updated_at=datetime.now())

        cands = list(self.s.scalars(select(Memory).where(
            Memory.entity_key == inc.entity_key, Memory.attribute == inc.attribute,
            Memory.status.in_(TRUSTED_STATUSES + ("PENDING_REVIEW",))).order_by(Memory.valid_from, Memory.id)))

        verdicts: list[Verdict] = []
        correction_target = None
        if is_correction:
            targets = [c for c in cands if c.status in ("ACTIVE", "SCHEDULED")
                       and (inc.context == "general" or c.context == inc.context)]
            if len(targets) == 1:
                correction_target = targets[0]
            elif len(targets) > 1:
                verdicts = [Verdict("REVIEW_REQUIRED", "R6E_AMBIGUOUS",
                                    f"Correction matches {len(targets)} current memories (contexts: "
                                    f"{', '.join(sorted({t.context for t in targets}))}); a human must choose which to correct.",
                                    t, "AMBIGUOUS_CORRECTION") for t in targets]
        if correction_target is not None:
            t = correction_target
            if t.value_key == inc.value_key:
                verdicts = [self._duplicate_verdict(inc, t)]
            else:
                verdicts = [Verdict("MODIFY", "R4_CORRECTION",
                                    f"Explicit correction: '{t.value}' -> '{inc.value}' for {t.entity}.{t.attribute} "
                                    f"(context {t.context}). Previous value kept in version history.", t, "CORRECTION")]
        elif not verdicts:
            verdicts = [self._compare(inc, c, is_update, vf_explicit) for c in cands]

        # ---- R7: low confidence can never become an established fact automatically
        if inc.confidence < LOW_CONFIDENCE_THRESHOLD and not any(v.decision == "REJECT" for v in verdicts):
            conflicting = [v for v in verdicts if v.decision in ("REVIEW_REQUIRED", "REPLACE", "MODIFY")]
            reason = (f"Confidence {inc.confidence:.2f} is below the {LOW_CONFIDENCE_THRESHOLD:.2f} threshold"
                      f"{' (hedged wording)' if hedged else ''}; held as unverified instead of becoming an established fact.")
            if conflicting:
                verdicts = [Verdict("REVIEW_REQUIRED", "R7_LOW_CONFIDENCE",
                                    reason + f" It also conflicts with memory #{v.existing.id} ('{v.existing.value}').",
                                    v.existing, "LOW_CONFIDENCE") for v in conflicting]
            else:
                verdicts = [Verdict("REVIEW_REQUIRED", "R7_LOW_CONFIDENCE", reason, None, "LOW_CONFIDENCE")]

        if not verdicts:
            verdicts = [Verdict("ADD", "R8_NEW", f"No existing memory for {inc.entity} / {inc.attribute}; stored as a new fact.")]
        return self._apply(inc, src, verdicts, text)

    # ---------------------------------------------------------------- validation / rejection
    def _validate(self, entity, attribute, value, confidence, vf, vu) -> list[str]:
        errs = []
        if not (entity or "").strip():
            errs.append("Entity is required.")
        elif len(entity) > MAX_ENTITY_LEN:
            errs.append(f"Entity is longer than {MAX_ENTITY_LEN} characters.")
        if not norm_attr(attribute):
            errs.append("Attribute is required.")
        if not (value or "").strip():
            errs.append("Value is required.")
        elif len(value) > MAX_VALUE_LEN:
            errs.append(f"Value is longer than {MAX_VALUE_LEN} characters.")
        if confidence is not None and not (isinstance(confidence, (int, float)) and 0 <= confidence <= 1):
            errs.append("Confidence must be a number between 0 and 1.")
        if vf and vu and vu < vf:
            errs.append("valid_until cannot be earlier than valid_from.")
        return errs

    def _reject_invalid(self, errors, text, src, mem_id) -> DecisionResult:
        reason = "Invalid input: " + " ".join(errors)
        log = DecisionLog(incoming_memory_id=None, incoming_text=text, decision="REJECT", rule_id="R0_VALIDATION",
                          reason=reason, confidence=1.0, source_id=src.id if src else None)
        self.s.add(log)
        self.s.commit()
        return DecisionResult("REJECT", "R0_VALIDATION", reason, 1.0, None, input_text=text, memory_status="NOT_STORED",
                              comparisons=[{"existing_id": None, "decision": "REJECT", "rule_id": "R0_VALIDATION", "reason": reason}])

    # ---------------------------------------------------------------- pairwise comparison rules
    def _duplicate_verdict(self, inc: Memory, c: Memory) -> Verdict:
        extra = ""
        if c.source_id != inc.source_id:
            extra = " The independent source corroborates the existing memory (SUPPORTS link recorded)."
        return Verdict("REJECT", "R1_DUPLICATE",
                       f"Duplicate of memory #{c.id}: same entity, attribute ('{c.attribute}'), value ('{c.value}') "
                       f"and context ('{c.context}').{extra}", c, kind="DUPLICATE")

    def _compare(self, inc: Memory, c: Memory, is_update: bool, vf_explicit: bool) -> Verdict:
        if c.context != inc.context:
            return Verdict("COEXIST", "R2_CONTEXT",
                           f"Different contexts: existing #{c.id} is '{c.context}', incoming is '{inc.context}'. "
                           f"Both can be true at the same time.", c, kind="CONTEXT")
        ov = overlaps(c.valid_from, c.valid_until, inc.valid_from, inc.valid_until)
        same_value = c.value_key == inc.value_key
        if same_value:
            if ov:
                return self._duplicate_verdict(inc, c)
            return Verdict("COEXIST", "R3_TEMPORAL", f"Same value as #{c.id} but in a non-overlapping validity period.", c, kind="TEMPORAL")
        if not ov:
            return Verdict("COEXIST", "R3_TEMPORAL",
                           f"Validity periods do not overlap (existing #{c.id}: {_fmt_period(c)}; incoming: {_fmt_period(inc)}).",
                           c, kind="TEMPORAL")
        # same context, different value, overlapping validity => real conflict
        if c.status == "PENDING_REVIEW":
            return Verdict("REVIEW_REQUIRED", "R6D_PENDING",
                           f"Conflicts with memory #{c.id} ('{c.value}') which is itself awaiting review.", c, "CONTRADICTION")
        if inc.valid_from < c.valid_from:
            if is_update:
                return Verdict("REVIEW_REQUIRED", "R6C_TEMPORAL",
                               f"Update wording, but incoming valid_from {inc.valid_from} predates existing #{c.id} "
                               f"(valid from {c.valid_from}); temporal order is inconsistent.", c, "TEMPORAL_INCONSISTENCY")
            return Verdict("COEXIST", "R3B_BACKFILL",
                           f"Incoming describes an earlier period than existing #{c.id}; its validity is truncated to end on "
                           f"{c.valid_from} and it is stored as history.", c, kind="BACKFILL")
        date_evidence = vf_explicit and inc.valid_from > c.valid_from and inc.confidence >= c.confidence
        if is_update or date_evidence:
            if inc.confidence < c.confidence - WEAKER_SOURCE_MARGIN:
                return Verdict("REVIEW_REQUIRED", "R6B_WEAK_UPDATE",
                               f"Claims an update to #{c.id} ('{c.value}') but confidence {inc.confidence:.2f} is much lower than "
                               f"the existing {c.confidence:.2f}.", c, "WEAK_UPDATE")
            if is_update:
                return Verdict("REPLACE", "R5A_UPDATE_LANGUAGE",
                               f"Update wording detected; '{inc.value}' replaces '{c.value}' (#{c.id}) from {inc.valid_from}.",
                               c, "UPDATE")
            return Verdict("REPLACE", "R5B_NEWER_DATE",
                           f"Explicit later valid-from ({inc.valid_from} > {c.valid_from}) with confidence "
                           f"{inc.confidence:.2f} >= {c.confidence:.2f}; '{inc.value}' replaces '{c.value}' (#{c.id}).", c, "UPDATE")
        return Verdict("REVIEW_REQUIRED", "R6_CONTRADICTION",
                       f"Incompatible values for the same entity, attribute and context ('{c.value}' vs '{inc.value}') with "
                       f"overlapping validity and no evidence that one is an update of the other.", c, "CONTRADICTION")

    # ---------------------------------------------------------------- applying decisions
    def _status_for(self, vf: date, vu: Optional[date], historical: bool = False) -> str:
        if vf > self.today:
            return "SCHEDULED"
        if vu is not None and vu <= self.today:
            return "SUPERSEDED" if historical else "EXPIRED"
        return "ACTIVE"

    def _dec_conf(self, rule_id: str, inc: Memory) -> float:
        return round(RULES[rule_id][1] * (0.5 + 0.5 * inc.confidence), 2)

    def _log(self, inc_id, existing_id, text, decision, rule_id, reason, conf, src_id, decided_by="engine"):
        self.s.add(DecisionLog(incoming_memory_id=inc_id, existing_memory_id=existing_id, incoming_text=text,
                               decision=decision, rule_id=rule_id, reason=reason, confidence=conf,
                               source_id=src_id, decided_by=decided_by))

    def _rel(self, rel_type: str, frm: int, to: int, note: str = "") -> Optional[tuple]:
        if frm == to or rel_type not in REL_TYPES:
            return None
        exists = self.s.scalar(select(MemoryRelationship.id).where(
            MemoryRelationship.from_memory_id == frm, MemoryRelationship.to_memory_id == to,
            MemoryRelationship.rel_type == rel_type))
        if exists:
            return None
        self.s.add(MemoryRelationship(from_memory_id=frm, to_memory_id=to, rel_type=rel_type, note=note))
        return (rel_type, frm, to)

    def _event(self, inc_id, inc_text, existing_id, ctype, expl, conf, rec, status="OPEN", note="") -> ConflictEvent:
        ev = ConflictEvent(incoming_memory_id=inc_id, incoming_text=inc_text, existing_memory_id=existing_id,
                           conflict_type=ctype, explanation=expl, confidence=conf, recommended_action=rec,
                           resolution_status=status, resolution_note=note,
                           resolved_at=datetime.now() if status != "OPEN" else None)
        self.s.add(ev)
        return ev

    def _recommend(self, inc: Memory, ex: Optional[Memory], ctype: str) -> str:
        if ctype in ("LOW_CONFIDENCE",) and ex is None:
            return "Verify with an authoritative source before approving; do not treat as fact until verified."
        if ex is None:
            return "Review manually."
        d = inc.confidence - ex.confidence
        if d > 0.10:
            return f"Lean towards APPROVE incoming (confidence {inc.confidence:.2f} vs existing {ex.confidence:.2f}); confirm first."
        if d < -0.10:
            return f"Lean towards REJECT incoming (confidence {inc.confidence:.2f} vs existing {ex.confidence:.2f})."
        return "Confidences are comparable: check an authoritative source, then APPROVE, REJECT or KEEP BOTH."

    def _apply(self, inc: Memory, src: Source, verdicts: list[Verdict], text: str) -> DecisionResult:
        primary = min(verdicts, key=lambda v: _PRIORITY[v.decision])
        decision = primary.decision
        rels: list = []
        conflicts: list = []
        comparisons: list = []

        def cmp_row(v: Verdict, decision_label: str):
            comparisons.append({"existing_id": v.existing.id if v.existing else None, "decision": decision_label,
                                "rule_id": v.rule_id, "reason": v.reason})

        # ---------- REJECT (duplicate) : keep an audit record, never an active duplicate
        if decision == "REJECT":
            v = primary
            inc.status, inc.status_reason = "REJECTED", f"Rejected: {v.reason}"
            self.s.add(inc)
            self.s.flush()
            if v.existing.source_id != inc.source_id:
                r = self._rel("SUPPORTS", inc.id, v.existing.id, "Independent source reports the same fact")
                rels.append(r) if r else None
            conf = self._dec_conf(v.rule_id, inc)
            self._log(inc.id, v.existing.id, text, "REJECT", v.rule_id, v.reason, conf, src.id)
            cmp_row(v, "REJECT")
            self.s.commit()
            return DecisionResult("REJECT", v.rule_id, v.reason, conf, inc.id, [v.existing.id], [], rels, comparisons,
                                  inc.status, input_text=text)

        # ---------- MODIFY : update in place, keep previous version
        if decision == "MODIFY":
            v = primary
            t = v.existing
            self._snapshot(t, f"MODIFY by correction from source '{src.name}': {text}")
            old_value = t.value
            t.value, t.value_key = inc.value, inc.value_key
            t.confidence, t.source_id, t.original_text = inc.confidence, src.id, text
            t.verification_status = inc.verification_status
            t.version, t.updated_at = t.version + 1, datetime.now()
            t.status_reason = f"Value corrected from '{old_value}' (version {t.version - 1})"
            conf = self._dec_conf(v.rule_id, inc)
            ev = self._event(None, text, t.id, "CORRECTION", v.reason, conf,
                             "No action needed: correction applied, previous value preserved in version history.",
                             "AUTO_RESOLVED", "Auto-resolved by rule R4_CORRECTION")
            self._log(None, t.id, text, "MODIFY", v.rule_id, v.reason, conf, src.id)
            cmp_row(v, "MODIFY")
            self.s.commit()
            return DecisionResult("MODIFY", v.rule_id, v.reason, conf, t.id, [t.id], [ev.id], rels, comparisons,
                                  t.status, input_text=text)

        # ---------- REVIEW_REQUIRED : store as pending, link CONTRADICTS, open conflict events
        if decision == "REVIEW_REQUIRED":
            inc.status = "PENDING_REVIEW"
            inc.status_reason = primary.reason
            self.s.add(inc)
            self.s.flush()
            involved = [v for v in verdicts if v.decision in ("REVIEW_REQUIRED", "REPLACE", "MODIFY")]
            ids = []
            for v in involved:
                reason = v.reason if v.decision == "REVIEW_REQUIRED" else \
                    v.reason + " (held for human review together with other conflicts)"
                ctype = v.conflict_type if v.decision == "REVIEW_REQUIRED" else "CONTRADICTION"
                rule = v.rule_id if v.decision == "REVIEW_REQUIRED" else "R6_CONTRADICTION"
                conf = self._dec_conf(rule, inc)
                if v.existing is not None:
                    r = self._rel("CONTRADICTS", inc.id, v.existing.id, ctype)
                    rels.append(r) if r else None
                    ids.append(v.existing.id)
                ev = self._event(inc.id, text, v.existing.id if v.existing else None, ctype, reason, conf,
                                 self._recommend(inc, v.existing, ctype))
                conflicts.append(ev)
                self._log(inc.id, v.existing.id if v.existing else None, text, "REVIEW_REQUIRED", rule, reason, conf, src.id)
                cmp_row(v, "REVIEW_REQUIRED")
            self.s.commit()
            conf = self._dec_conf(primary.rule_id, inc)
            return DecisionResult("REVIEW_REQUIRED", primary.rule_id, primary.reason, conf, inc.id, ids,
                                  [c.id for c in conflicts], rels, comparisons, inc.status, input_text=text)

        # ---------- REPLACE : supersede older memories, activate incoming
        if decision == "REPLACE":
            repl = [v for v in verdicts if v.decision == "REPLACE"]
            self.s.add(inc)
            self.s.flush()
            for v in repl:
                c = v.existing
                new_until = max(inc.valid_from, c.valid_from)
                if c.valid_until is None or c.valid_until > new_until:
                    c.valid_until = new_until
                if c.valid_until <= self.today:
                    c.status = "SUPERSEDED"
                c.status_reason = f"Superseded by memory #{inc.id} on {inc.valid_from}"
                c.updated_at = datetime.now()
                r = self._rel("SUPERSEDES", inc.id, c.id, f"{c.value} -> {inc.value}")
                rels.append(r) if r else None
                conf = self._dec_conf(v.rule_id, inc)
                ev = self._event(inc.id, text, c.id, "UPDATE", v.reason, conf,
                                 "No action needed: auto-resolved, previous memory kept as history.",
                                 "AUTO_RESOLVED", f"Auto-resolved by rule {v.rule_id}")
                conflicts.append(ev)
                self._log(inc.id, c.id, text, "REPLACE", v.rule_id, v.reason, conf, src.id)
                cmp_row(v, "REPLACE")
            for v in verdicts:
                if v.decision == "COEXIST":
                    cmp_row(v, "COEXIST")
                    if v.kind == "CONTEXT":
                        r = self._rel("RELATED_TO", inc.id, v.existing.id, "different context")
                        rels.append(r) if r else None
            inc.status = self._status_for(inc.valid_from, inc.valid_until)
            self.s.commit()
            conf = self._dec_conf(primary.rule_id, inc)
            return DecisionResult("REPLACE", primary.rule_id, primary.reason, conf, inc.id, [v.existing.id for v in repl],
                                  [c.id for c in conflicts], rels, comparisons, inc.status, input_text=text)

        # ---------- COEXIST / ADD
        co = [v for v in verdicts if v.decision == "COEXIST"]
        backfill = [v for v in co if v.kind == "BACKFILL"]
        historical = False
        if backfill:
            end = min(v.existing.valid_from for v in backfill)
            inc.valid_until = end if inc.valid_until is None else min(inc.valid_until, end)
            historical = True
        self.s.add(inc)
        self.s.flush()
        inc.status = self._status_for(inc.valid_from, inc.valid_until, historical)
        if decision == "COEXIST":
            for v in co:
                if v.kind == "BACKFILL":
                    r = self._rel("SUPERSEDES", v.existing.id, inc.id, "newer fact supersedes this older record")
                else:
                    r = self._rel("RELATED_TO", inc.id, v.existing.id, v.kind.lower())
                rels.append(r) if r else None
                conf = self._dec_conf(v.rule_id, inc)
                self._log(inc.id, v.existing.id, text, "COEXIST", v.rule_id, v.reason, conf, src.id)
                cmp_row(v, "COEXIST")
            self.s.commit()
            conf = self._dec_conf(primary.rule_id, inc)
            return DecisionResult("COEXIST", primary.rule_id, primary.reason, conf, inc.id, [v.existing.id for v in co],
                                  [], rels, comparisons, inc.status, input_text=text)
        conf = self._dec_conf("R8_NEW", inc)
        self._log(inc.id, None, text, "ADD", "R8_NEW", primary.reason, conf, src.id)
        cmp_row(primary, "ADD")
        self.s.commit()
        return DecisionResult("ADD", "R8_NEW", primary.reason, conf, inc.id, [], [], rels, comparisons, inc.status,
                              input_text=text)

    # ---------------------------------------------------------------- versions, edit, delete
    def _snapshot(self, m: Memory, reason: str) -> None:
        self.s.add(MemoryVersion(memory_id=m.id, version=m.version, entity=m.entity, attribute=m.attribute,
                                 value=m.value, context=m.context, confidence=m.confidence, valid_from=m.valid_from,
                                 valid_until=m.valid_until, status=m.status, source_id=m.source_id,
                                 original_text=m.original_text, change_reason=reason))

    def update_memory(self, memory_id: int, reason: str = "Manual edit", **fields) -> Memory:
        """Human edit. Allowed: entity, attribute, value, context, confidence, valid_from, valid_until.
        The previous state is always preserved in memory_versions."""
        m = self.s.get(Memory, memory_id)
        if not m or m.status == "DELETED":
            raise ValueError(f"Memory {memory_id} not found")
        allowed = {"entity", "attribute", "value", "context", "confidence", "valid_from", "valid_until"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"Fields not editable: {sorted(bad)}")
        new = {k: getattr(m, k) for k in allowed}
        new.update(fields)
        errs = self._validate(new["entity"], new["attribute"], new["value"], new["confidence"], new["valid_from"], new["valid_until"])
        if errs:
            raise ValueError(" ".join(errs))
        self._snapshot(m, reason)
        m.entity, m.entity_key = display_entity(new["entity"]), norm_entity_key(new["entity"])
        m.attribute = norm_attr(new["attribute"])
        m.value, m.value_key = re.sub(r"\s+", " ", new["value"].strip()), norm_value_key(new["value"])
        m.context, m.confidence = norm_context(new["context"]), round(float(new["confidence"]), 2)
        m.valid_from, m.valid_until = new["valid_from"], new["valid_until"]
        m.version, m.updated_at = m.version + 1, datetime.now()
        m.status_reason = f"{reason} (version {m.version})"
        self._log(None, m.id, f"manual edit of #{m.id}", "MODIFY", "MANUAL_EDIT", reason, 1.0, m.source_id, "human")
        self.s.commit()
        return m

    def delete_memory(self, memory_id: int, reason: str = "Deleted by user") -> Memory:
        """Soft delete: the row and its history are kept for auditability, but it is excluded from retrieval."""
        m = self.s.get(Memory, memory_id)
        if not m:
            raise ValueError(f"Memory {memory_id} not found")
        self._snapshot(m, f"DELETE: {reason}")
        m.status, m.status_reason, m.updated_at = "DELETED", reason, datetime.now()
        m.version += 1
        self.s.commit()
        return m

    def add_relationship(self, from_id: int, to_id: int, rel_type: str, note: str = "") -> MemoryRelationship:
        if rel_type not in REL_TYPES:
            raise ValueError(f"Relationship type must be one of {REL_TYPES}")
        if from_id == to_id:
            raise ValueError("A memory cannot be related to itself")
        if not self.s.get(Memory, from_id) or not self.s.get(Memory, to_id):
            raise ValueError("Both memories must exist")
        if self._rel(rel_type, from_id, to_id, note) is None:
            raise ValueError("That relationship already exists")
        self.s.commit()
        return self.s.scalar(select(MemoryRelationship).where(
            MemoryRelationship.from_memory_id == from_id, MemoryRelationship.to_memory_id == to_id,
            MemoryRelationship.rel_type == rel_type))

    # ---------------------------------------------------------------- human review
    def resolve_conflict(self, conflict_id: int, action: str, note: str = "") -> list[int]:
        """action: APPROVE (accept incoming), REJECT (keep existing, reject incoming), KEEP_BOTH.
        Resolves every open event that belongs to the same incoming memory. Returns resolved event ids."""
        action = action.upper()
        if action not in ("APPROVE", "REJECT", "KEEP_BOTH"):
            raise ValueError("action must be APPROVE, REJECT or KEEP_BOTH")
        ev = self.s.get(ConflictEvent, conflict_id)
        if not ev or ev.resolution_status != "OPEN":
            raise ValueError("Conflict not found or already resolved")
        inc = ev.incoming
        group = list(self.s.scalars(select(ConflictEvent).where(
            ConflictEvent.incoming_memory_id == inc.id, ConflictEvent.resolution_status == "OPEN")))
        src_id = inc.source_id
        text = inc.original_text
        label = {"APPROVE": "approved", "REJECT": "rejected", "KEEP_BOTH": "kept both"}[action]
        for e in group:
            ex = e.existing
            if action == "APPROVE":
                if ex is not None and ex.status in TRUSTED_STATUSES + ("PENDING_REVIEW",) and ex.context == inc.context \
                        and ex.value_key != inc.value_key and e.conflict_type != "AMBIGUOUS_CORRECTION":
                    new_until = max(inc.valid_from, ex.valid_from)
                    if ex.valid_until is None or ex.valid_until > new_until:
                        ex.valid_until = new_until
                    if ex.valid_until <= self.today:
                        ex.status = "SUPERSEDED"
                    ex.status_reason = f"Superseded by memory #{inc.id} after human approval"
                    ex.updated_at = datetime.now()
                    self._drop_rel("CONTRADICTS", inc.id, ex.id)
                    self._rel("SUPERSEDES", inc.id, ex.id, "human-approved replacement")
                dec, rule = ("REPLACE" if ex is not None else "ADD"), "HUMAN_APPROVE"
            elif action == "REJECT":
                dec, rule = "REJECT", "HUMAN_REJECT"
            else:
                if ex is not None:
                    self._drop_rel("CONTRADICTS", inc.id, ex.id)
                    self._rel("RELATED_TO", inc.id, ex.id, "human: both kept")
                dec, rule = "COEXIST", "HUMAN_KEEP_BOTH"
            e.resolution_status, e.resolved_at = "RESOLVED", datetime.now()
            e.resolution_note = f"Human {label}. {note}".strip()
            self._log(inc.id, ex.id if ex else None, text, dec, rule, f"Human review {label} the incoming memory. {note}".strip(),
                      1.0, src_id, "human")
        if action == "REJECT":
            inc.status, inc.status_reason = "REJECTED", f"Rejected by human reviewer. {note}".strip()
        else:
            inc.status = self._status_for(inc.valid_from, inc.valid_until)
            inc.verification_status = "HUMAN_VERIFIED"
            inc.status_reason = f"Accepted by human reviewer. {note}".strip()
        inc.updated_at = datetime.now()
        self.s.commit()
        return [e.id for e in group]

    def _drop_rel(self, rel_type: str, frm: int, to: int) -> None:
        for r in self.s.scalars(select(MemoryRelationship).where(
                MemoryRelationship.from_memory_id == frm, MemoryRelationship.to_memory_id == to,
                MemoryRelationship.rel_type == rel_type)):
            self.s.delete(r)
        self.s.flush()

    # ---------------------------------------------------------------- JSON import
    def import_json(self, items: list, source_name: str = "Imported JSON", reliability: float = 0.9,
                    verification: str = "UNVERIFIED") -> list[DecisionResult]:
        src = self.get_or_create_source(source_name, "imported_json", f"Imported from JSON file: {source_name}",
                                        reliability, verification)
        out = []
        for it in items:
            if not isinstance(it, dict):
                out.append(self._reject_invalid(["Each JSON item must be an object."], str(it), src, None))
                continue
            try:
                vf = date.fromisoformat(it["valid_from"]) if it.get("valid_from") else None
                vu = date.fromisoformat(it["valid_until"]) if it.get("valid_until") else None
            except ValueError:
                out.append(self._reject_invalid(["Dates must be ISO format YYYY-MM-DD."], str(it), src, None))
                continue
            if it.get("text"):
                out.append(self.ingest_text(it["text"], src, vf, vu, it.get("context"), it.get("confidence")))
            else:
                out.append(self.ingest_structured(
                    str(it.get("entity", "")), str(it.get("attribute", "")), str(it.get("value", "")),
                    it.get("context", "general"), src, None, it.get("confidence"), vf, vu,
                    bool(it.get("is_update")), bool(it.get("is_correction"))))
        return out


def _fmt_period(m: Memory) -> str:
    return f"{m.valid_from} -> {m.valid_until or 'open'}"

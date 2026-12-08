"""Context-aware retrieval over stored memories.

Rule-based parts : entity matching, attribute matching, context filter, temporal filter, intent keywords.
Similarity part  : scikit-learn TF-IDF + cosine similarity (lexical overlap, NOT neural semantic understanding).
No generative model is used; answers are assembled only from stored records. If the evidence is
missing the engine says so instead of guessing.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import select
from sqlalchemy.orm import Session

from database import (ConflictEvent, Memory, MemoryRelationship, Source, TRUSTED_STATUSES)
from temporal_engine import is_valid_during, is_valid_on, month_window

LOW_CONF_QUERY_THRESHOLD = 0.60
TFIDF_MIN_SCORE = 0.30
_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
_STOP = set("""a an the what which who when where how does do did is are was were of in on at for to from by with and or
 show me all about any that this these those it its their used use uses using has have had version currently current
 now today list tell give""".split())
_ATTR_SYNONYMS = {  # query word -> attribute key
    "language": "programming_language", "programming": "programming_language", "runtime": "programming_language",
    "os": "operating_system", "operating": "operating_system", "system": "operating_system",
    "db": "database", "engine": "database", "backup": "backup_frequency", "frequency": "backup_frequency",
    "deadline": "deadline", "due": "deadline", "role": "role", "title": "role", "job": "role",
    "memory": "memory_gb", "ram": "memory_gb", "owner": "owner", "status": "status",
}


@dataclass
class RetrievedMemory:
    memory: Memory
    reasons: list = field(default_factory=list)
    score: Optional[float] = None


@dataclass
class QueryResult:
    question: str
    intent: str
    answerable: bool
    answer: str
    results: list = field(default_factory=list)       # list[RetrievedMemory]
    explanation: list = field(default_factory=list)   # reasoning steps (strings)
    as_of: Optional[date] = None
    window: Optional[tuple] = None
    confidence: Optional[float] = None
    extra: list = field(default_factory=list)         # e.g. contradiction pairs (rows of dicts)


def _tok(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9.]+", s.lower()) if t]


def _stem(t: str) -> str:
    return re.sub(r"(ing|ies|s)$", "", t) if len(t) > 4 else t


def _mem_doc(m: Memory) -> str:
    return f"{m.entity} {m.attribute.replace('_', ' ')} {m.value} {m.context} {m.original_text}"


def tfidf_rank(question: str, memories: list[Memory]) -> list[tuple[Memory, float]]:
    """Rank memories by TF-IDF cosine similarity to the question (lexical similarity)."""
    if not memories:
        return []
    docs = [_mem_doc(m) for m in memories]
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        mat = vec.fit_transform(docs + [question])
    except ValueError:  # empty vocabulary
        return [(m, 0.0) for m in memories]
    sims = cosine_similarity(mat[-1], mat[:-1]).ravel()
    return sorted(zip(memories, [float(x) for x in sims]), key=lambda x: -x[1])


class RetrievalEngine:
    def __init__(self, session: Session, today: Optional[date] = None):
        self.s = session
        self.today = today or date.today()

    # ----------------------------------------------------------- query understanding
    def _all(self, statuses=None) -> list[Memory]:
        q = select(Memory).where(Memory.status != "DELETED")
        if statuses:
            q = q.where(Memory.status.in_(statuses))
        return list(self.s.scalars(q))

    def _match_entities(self, q: str, mems: list[Memory]) -> list[tuple[str, str]]:
        keys = {m.entity_key: m.entity for m in mems}
        text, found = " " + re.sub(r"[^a-z0-9. ]+", " ", re.sub(r"['\u2019]s\b", "", q.lower())) + " ", []
        for k in sorted(keys, key=len, reverse=True):          # longest first; consume matched span
            pat = " " + re.sub(r"[^a-z0-9. ]+", " ", k) + " "
            idx = text.find(pat)
            if idx < 0:
                continue
            nxt = text[idx + len(pat):].split(" ", 1)[0]
            if len(nxt) == 1 and nxt.isalnum():                 # "Server Z" must not match the generic entity "Server"
                continue
            found.append((k, keys[k]))
            text = text[:idx] + " " + text[idx + len(pat):]
        return found

    def _match_attributes(self, q: str, mems: list[Memory]) -> list[tuple[str, str]]:
        qt = {_stem(t) for t in _tok(q) if t not in _STOP}
        attrs = {m.attribute for m in mems}
        hits: dict[str, str] = {}
        for a in attrs:
            at = {_stem(t) for t in a.split("_")}
            common = qt & at
            if common and (len(common) == len(at) or len(common) >= 1):
                hits[a] = f"question word '{sorted(common)[0]}' matches attribute '{a}'"
        for w in qt:
            tgt = _ATTR_SYNONYMS.get(w)
            if tgt in attrs and tgt not in hits:
                hits[tgt] = f"question word '{w}' is a known synonym of attribute '{tgt}'"
        for m in mems:   # question mentions a value term (e.g. "python") -> its attribute
            vt = {_stem(t) for t in _tok(m.value) if not t.replace(".", "").isdigit()}
            if vt & qt and m.attribute not in hits:
                hits[m.attribute] = f"question word '{sorted(vt & qt)[0]}' appears in a stored value of '{m.attribute}'"
        return list(hits.items())

    def _parse_time(self, q: str, candidates: list[Memory]):
        ql = q.lower()
        m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", ql)
        if m:
            try:
                return "day", date(int(m[1]), int(m[2]), int(m[3])), f"explicit date {m[0]}"
            except ValueError:
                pass
        m = re.search(r"\b(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b", ql)
        if m and not (m[1] == "may" and not re.search(r"\bmay\s+\d", ql)):
            yr = int(m[3]) if m[3] else self._infer_year(_MONTHS[m[1]], int(m[2]), candidates)
            try:
                return "day", date(yr, _MONTHS[m[1]], int(m[2])), f"explicit date {m[1].title()} {m[2]}, {yr}"
            except ValueError:
                pass
        m = re.search(r"\b(?:in|during|of|for|as of|by)\s+(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\b(?:\s+(\d{4}))?", ql)
        if not m:
            m = re.search(r"\b(january|february|march|april|june|july|august|september|october|november|december)\b(?:\s+(\d{4}))?", ql)
        if m:
            mon = _MONTHS[m[1]]
            if m[2]:
                yr, how = int(m[2]), "year given in the question"
            else:
                yr, how = self._infer_year(mon, None, candidates), "year inferred: latest year in which stored memories are valid in that month"
            a, b = month_window(yr, mon)
            return "window", (a, b), f"month window {a} .. {b} ({how})"
        m = re.search(r"\b(?:in|during|of|as of)\s+(\d{4})\b", ql)
        if m:
            return "window", (date(int(m[1]), 1, 1), date(int(m[1]), 12, 31)), f"year {m[1]}"
        if re.search(r"\b(currently|current|now|today|latest|right now)\b", ql):
            return "day", self.today, "current-time keyword in question"
        return "day", self.today, "no time given: defaulting to today"

    def _infer_year(self, month: int, day: Optional[int], mems: list[Memory]) -> int:
        # prefer years in which the scoped memories have a start/end date (their "event years"), newest first;
        # an open-ended memory is valid in every later year, which would otherwise always pick the current year
        event_years = sorted({y for m in mems if m.status in TRUSTED_STATUSES
                              for y in (m.valid_from.year, m.valid_until.year if m.valid_until else None)
                              if y and y <= self.today.year}, reverse=True)
        for yr in event_years + list(range(self.today.year, self.today.year - 8, -1)):
            a, b = month_window(yr, month)
            if day:
                try:
                    a = b = date(yr, month, day)
                except ValueError:
                    continue
            if any(is_valid_during(m, a, b) for m in mems):
                return yr
        return self.today.year if date(self.today.year, month, 1) <= self.today else self.today.year - 1

    # ----------------------------------------------------------- public API
    def ask(self, question: str) -> QueryResult:
        q = (question or "").strip()
        if not q:
            return QueryResult(q, "none", False, "Please enter a question.")
        ql = q.lower()
        all_mems = self._all()
        trusted = [m for m in all_mems if m.status in TRUSTED_STATUSES]
        if not all_mems:
            return QueryResult(q, "none", False, "The memory store is empty, so the system cannot answer reliably.")
        known = {m.entity_key for m in all_mems}
        for mm in re.finditer(r"\b([A-Z][a-z]+ [A-Z0-9])(?![A-Za-z0-9])", q):   # e.g. "Server Z": a named entity we do not have
            first = mm.group(1).split()[0].lower()
            if mm.group(1).lower() not in known and first not in ("what", "which", "who", "how", "where", "when", "show", "list", "does", "did"):
                return QueryResult(q, "unknown_entity", False,
                                   f"The system cannot answer reliably: there is no stored entity named '{mm.group(1)}'.",
                                   [], [f"Entity '{mm.group(1)}' was recognised as a name in the question but does not exist in memory."])
        ents = self._match_entities(q, all_mems)
        ent_keys = {k for k, _ in ents}
        steps = []
        if ents:
            steps.append("Entity match (rule-based): " + ", ".join(f"'{d}'" for _, d in ents))

        if re.search(r"contradict|conflict|inconsisten|disagree", ql):
            return self._q_contradictions(q, ent_keys, steps)
        if re.search(r"low[- ]confidence|unreliable|uncertain|doubtful|least confident", ql):
            return self._q_low_conf(q, ent_keys, steps)
        if re.search(r"pending|awaiting|needs? review|require[sd]? review|unverified", ql):
            return self._q_pending(q, ent_keys, steps)
        src_res = self._q_source(q, ql, ent_keys, steps, all_mems)
        if src_res:
            return src_res
        if not ents:
            return self._q_fallback(q, all_mems, steps)

        scope = [m for m in all_mems if m.entity_key in ent_keys]
        # context filter
        ctxs = {m.context for m in scope if m.context != "general"}
        asked_ctx = [c for c in ctxs if re.search(rf"\b{re.escape(c)}\b", ql)] or \
                    [c for c in ("production", "development", "staging", "test") if re.search(rf"\b{c}\b|\b{c[:4]}\b", ql) and c in ctxs]
        attrs = self._match_attributes(q, scope)
        if attrs:
            steps.extend("Attribute match (rule-based): " + why for _, why in attrs)
        attr_keys = {a for a, _ in attrs}

        if re.search(r"histor|timeline|all (the )?(information|info|facts|memories)|previous|past|over time|ever", ql):
            return self._q_history(q, scope, attr_keys, asked_ctx, steps)

        mode, t, why = self._parse_time(q, scope)
        steps.append(f"Temporal filter: {why}")
        pool = [m for m in scope if (not attr_keys or m.attribute in attr_keys)]
        if asked_ctx:
            pool = [m for m in pool if m.context in asked_ctx]
            steps.append("Context filter: " + ", ".join(asked_ctx))
        if mode == "day":
            valid = [m for m in pool if is_valid_on(m, t)]
            as_of, window = t, None
        else:
            valid = [m for m in pool if is_valid_during(m, *t)]
            as_of, window = None, t
        ranked = dict(tfidf_rank(q, valid))
        valid.sort(key=lambda m: (m.attribute, m.context, m.valid_from))
        if not valid:
            pend = [m for m in pool if m.status == "PENDING_REVIEW"]
            msg = "The system cannot answer reliably: no established memory for that entity/attribute is valid for the requested time."
            if pend:
                msg += " There is unverified information awaiting human review: " + "; ".join(
                    f"'{m.value}' (confidence {m.confidence:.2f})" for m in pend) + "."
            return QueryResult(q, "fact_lookup", False, msg, [RetrievedMemory(m, ["awaiting review - NOT used as an answer"], None) for m in pend],
                               steps, as_of, window)
        results = []
        for m in valid:
            rs = [f"entity '{m.entity}' matched", f"valid {m.valid_from} -> {m.valid_until or 'open-ended'} "
                  f"({'on ' + str(t) if mode == 'day' else 'overlaps ' + str(t[0]) + '..' + str(t[1])})",
                  f"status {m.status}", f"TF-IDF lexical similarity to question: {ranked.get(m, 0):.2f}"]
            if m.attribute in attr_keys:
                rs.insert(1, f"attribute '{m.attribute}' matched")
            results.append(RetrievedMemory(m, rs, ranked.get(m)))
        lines = [f"{m.entity} - {m.attribute.replace('_', ' ')}: {m.value}"
                 + (f" [context: {m.context}]" if m.context != "general" else "")
                 + f" (valid {m.valid_from} -> {m.valid_until or 'open'}; confidence {m.confidence:.2f}; {m.verification_status.lower()})"
                 for m in valid]
        same = {}
        for m in valid:
            same.setdefault((m.attribute, m.context), []).append(m)
        notes = []
        if any(len(v) > 1 for v in same.values()):
            notes.append("Several values were valid in that window (the fact changed during it).")
        if not asked_ctx and len({m.context for m in valid if m.attribute == valid[0].attribute}) > 1:
            notes.append("Answers differ by context; none was specified in the question.")
        if not attr_keys and len({m.attribute for m in valid}) > 1:
            notes.append("No single attribute was identified, so all valid attributes of the entity are listed.")
        ans = ("\n".join(lines) + ("\n" + " ".join(notes) if notes else ""))
        return QueryResult(q, "fact_lookup", True, ans, results, steps, as_of, window, min(m.confidence for m in valid))

    # ----------------------------------------------------------- specific intents
    def _q_history(self, q, scope, attr_keys, ctx, steps):
        pool = [m for m in scope if m.status in TRUSTED_STATUSES + ("PENDING_REVIEW",) and (not attr_keys or m.attribute in attr_keys)
                and (not ctx or m.context in ctx)]
        steps.append("Intent: full history (all trusted versions plus items awaiting review, excluding rejected/deleted)")
        if not pool:
            return QueryResult(q, "history", False, "No stored history for that entity/attribute; the system cannot answer reliably.", [], steps)
        pool.sort(key=lambda m: (m.attribute, m.context, m.valid_from))
        res = [RetrievedMemory(m, [f"entity '{m.entity}' matched", f"status {m.status}", f"valid {m.valid_from} -> {m.valid_until or 'open'}"]) for m in pool]
        ans = "\n".join(f"{m.entity} - {m.attribute.replace('_', ' ')} = {m.value} [{m.context}] "
                        f"{m.valid_from} -> {m.valid_until or 'open'} ({m.status}, confidence {m.confidence:.2f})" for m in pool)
        return QueryResult(q, "history", True, ans, res, steps, None, None, min(m.confidence for m in pool))

    def _q_contradictions(self, q, ent_keys, steps):
        steps.append("Intent: contradictions -> read CONTRADICTS relationships from the database")
        rels = list(self.s.scalars(select(MemoryRelationship).where(MemoryRelationship.rel_type == "CONTRADICTS")))
        rows, res = [], []
        for r in rels:
            a, b = r.from_memory, r.to_memory
            if ent_keys and a.entity_key not in ent_keys:
                continue
            ev = self.s.scalar(select(ConflictEvent).where(ConflictEvent.incoming_memory_id == a.id, ConflictEvent.existing_memory_id == b.id))
            state = ev.resolution_status if ev else "n/a"
            rows.append({"memory_a": a.id, "value_a": a.value, "memory_b": b.id, "value_b": b.value,
                         "entity": a.entity, "attribute": a.attribute, "review_state": state})
            for m in (a, b):
                if all(x.memory.id != m.id for x in res):
                    res.append(RetrievedMemory(m, ["participates in a CONTRADICTS relationship"]))
        if not rows:
            return QueryResult(q, "contradictions", True, "No contradicting memories are recorded.", [], steps, extra=[])
        ans = "\n".join(f"#{r['memory_a']} '{r['value_a']}' contradicts #{r['memory_b']} '{r['value_b']}' "
                        f"({r['entity']} / {r['attribute']}; review: {r['review_state']})" for r in rows)
        return QueryResult(q, "contradictions", True, ans, res, steps, confidence=min(x.memory.confidence for x in res), extra=rows)

    def _q_low_conf(self, q, ent_keys, steps):
        steps.append(f"Intent: low confidence -> memories with confidence < {LOW_CONF_QUERY_THRESHOLD} (rejected/deleted excluded)")
        ms = [m for m in self._all() if m.status not in ("REJECTED", "DELETED") and m.confidence < LOW_CONF_QUERY_THRESHOLD
              and (not ent_keys or m.entity_key in ent_keys)]
        if not ms:
            return QueryResult(q, "low_confidence", True, "No memories fall below the confidence threshold.", [], steps)
        ms.sort(key=lambda m: m.confidence)
        res = [RetrievedMemory(m, [f"confidence {m.confidence:.2f} < {LOW_CONF_QUERY_THRESHOLD}", f"status {m.status}"]) for m in ms]
        ans = "\n".join(f"#{m.id} {m.entity} {m.attribute} = {m.value} (confidence {m.confidence:.2f}, {m.status})" for m in ms)
        return QueryResult(q, "low_confidence", True, ans, res, steps, confidence=ms[0].confidence)

    def _q_pending(self, q, ent_keys, steps):
        steps.append("Intent: memories awaiting human review (status PENDING_REVIEW)")
        ms = [m for m in self._all(("PENDING_REVIEW",)) if not ent_keys or m.entity_key in ent_keys]
        if not ms:
            return QueryResult(q, "pending", True, "Nothing is awaiting review.", [], steps)
        res = [RetrievedMemory(m, [m.status_reason or "awaiting review"]) for m in ms]
        ans = "\n".join(f"#{m.id} {m.entity} {m.attribute} = {m.value} (confidence {m.confidence:.2f})" for m in ms)
        return QueryResult(q, "pending", True, ans, res, steps, confidence=min(m.confidence for m in ms))

    def _q_source(self, q, ql, ent_keys, steps, all_mems):
        if not re.search(r"\bsource|came from|originat|provenance|provided by|reported by|where did|ingested|imported|\bfrom\b", ql):
            return None
        strong = bool(re.search(r"\bsource|came from|originat|provenance|provided by|reported by|where did|ingested", ql))
        srcs = list(self.s.scalars(select(Source)))
        qtok = {_stem(t) for t in _tok(ql) if t not in _STOP and len(t) > 2}
        matched = []
        for s in srcs:
            name_tok = {_stem(t) for t in _tok(s.name) if t not in _STOP and len(t) > 2}
            if s.name.lower() in ql or (name_tok and len(name_tok & qtok) >= min(2, len(name_tok)) and name_tok & qtok):
                matched.append(s)
        type_words = {"user": "user_input", "demo": "demonstration", "demonstration": "demonstration",
                      "import": "imported_json", "json": "imported_json", "system": "system_generated", "generated": "system_generated"}
        types = {type_words[w] for w in re.findall(r"[a-z]+", ql) if w in type_words} if re.search(r"source|from|came|originat|type", ql) else set()
        if not matched and types:
            matched = [s for s in srcs if s.source_type in types]
            steps.append("Source-type match: " + ", ".join(sorted(types)))
        if matched:
            ids = {s.id for s in matched}
            ms = [m for m in all_mems if m.source_id in ids and m.status != "DELETED" and (not ent_keys or m.entity_key in ent_keys)]
            steps.append("Source match (rule-based): " + ", ".join(f"'{s.name}'" for s in matched))
            if not ms:
                return QueryResult(q, "source", True, "That source has no stored memories.", [], steps)
            res = [RetrievedMemory(m, [f"source '{m.source.name}' ({m.source.source_type})", f"status {m.status}"]) for m in ms]
            ans = "\n".join(f"#{m.id} {m.entity} {m.attribute} = {m.value} [{m.status}] via '{m.source.name}'" for m in ms[:50])
            return QueryResult(q, "source", True, ans, res, steps, confidence=min(m.confidence for m in ms))
        if ent_keys and strong:   # provenance of an entity's memories
            ms = [m for m in all_mems if m.entity_key in ent_keys and m.status not in ("DELETED",)]
            steps.append("Intent: provenance of the matched entity's memories")
            res = [RetrievedMemory(m, [f"source '{m.source.name}' ({m.source.source_type}, {m.verification_status})"]) for m in ms]
            ans = "\n".join(f"#{m.id} {m.attribute} = {m.value} <- '{m.source.name}' ({m.source.source_type}, {m.verification_status})" for m in ms)
            return QueryResult(q, "source", bool(ms), ans or "No memories.", res, steps)
        if strong and re.search(r"\bsource", ql):
            return QueryResult(q, "source", False, "I could not tell which source you mean. Known sources: " + ", ".join(s.name for s in srcs), [], steps)
        return None

    def _q_fallback(self, q, all_mems, steps):
        steps.append("No known entity in the question")
        today = self.today
        pool = [m for m in all_mems if is_valid_on(m, today)]
        qt = {_stem(t) for t in _tok(q) if t not in _STOP and len(t) > 2 and not t.replace(".", "").isdigit()}
        kw = [m for m in pool if qt & {_stem(t) for t in _tok(m.value) if not t.replace(".", "").isdigit()}]
        if kw:
            steps.append("Keyword match (rule-based) between question words and stored values; filtered to memories valid today")
            res = [RetrievedMemory(m, [f"value '{m.value}' contains a question keyword", f"valid on {today}"]) for m in kw]
            ans = "\n".join(f"{m.entity} - {m.attribute.replace('_', ' ')}: {m.value}"
                            + (f" [context: {m.context}]" if m.context != "general" else "") for m in kw)
            return QueryResult(q, "keyword", True, ans, res, steps, today, None, min(m.confidence for m in kw))
        steps.append("Falling back to TF-IDF lexical similarity (reference only; similarity is not evidence of an answer)")
        ranked = [(m, s) for m, s in tfidf_rank(q, [m for m in all_mems if m.status in TRUSTED_STATUSES]) if s >= TFIDF_MIN_SCORE][:5]
        res = [RetrievedMemory(m, [f"TF-IDF lexical similarity {s:.2f}"], s) for m, s in ranked]
        msg = ("The system cannot answer reliably: the question does not match any stored entity or value. "
               + ("The most lexically similar records are listed for reference only, not as an answer." if ranked else
                  "No stored memory is similar enough to be useful."))
        return QueryResult(q, "fallback", False, msg, res, steps)

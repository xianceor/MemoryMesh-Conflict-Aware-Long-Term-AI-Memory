# MemoryMesh — Conflict-Aware Long-Term AI Memory
**Problem ID:** SNH-AI-03 · **Stack:** Python 3.11+, Streamlit, SQLite, SQLAlchemy, Pandas, PyVis, NetworkX, scikit-learn (TF-IDF)

MemoryMesh is a local-first memory manager that decides what to do with each new piece of information:
**REPLACE**, **MODIFY**, **COEXIST**, **REJECT**, or **REQUIRE HUMAN REVIEW** — while tracking temporal validity, provenance, confidence, contradictions, context and dependencies.

> **Honesty note.** The decision engine is **deterministic, rule-based Python**. There is **no LLM, no generative AI, no neural embeddings and no API key** anywhere. The only statistical component is **scikit-learn TF-IDF cosine similarity** (lexical overlap), used to rank retrieved memories and as a last-resort reference list. The app makes no network calls at run time.

## 1. Quick start
**macOS:** double-click `RUN_MAC.command` (first time: right-click → Open; or in Terminal: `chmod +x RUN_MAC.command && ./RUN_MAC.command`).
**Windows:** double-click `RUN_WINDOWS.bat`.

The launcher checks for Python ≥ 3.11, creates `.venv`, installs `requirements.txt` (internet needed only for this step), creates the SQLite database, loads sample data **only if the database is empty**, starts Streamlit and opens http://localhost:8501. After installation it works offline.

Manual alternative:
```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Run tests: `python -m pytest -q` · Re-run evaluation: `python evaluation.py`
If macOS blocks the launcher: `xattr -dr com.apple.quarantine .` in the project folder. If Python is missing: install from python.org or `brew install python@3.12`.

## 2. Architecture
```
app.py              Streamlit UI (6 pages)
memory_engine.py    parser + validation + decision rules + versioning + human review + JSON import
temporal_engine.py  interval arithmetic, validity-at-date, status roll-forward
retrieval_engine.py question understanding (entity/attribute/context/time/intent) + TF-IDF ranking
graph_engine.py     NetworkX model -> PyVis HTML, built live from SQLite
database.py         SQLAlchemy models, constraints, indexes, auto-init
seed_data.py        sample dataset (built by running the real engine) + 6 demo scenarios (sandbox DBs)
evaluation.py       precision/recall/F1 + retrieval accuracy on tests/eval_dataset.json
tests/              56 pytest tests
```
Flow: `text/form/JSON → parse → validate → score confidence → compare with same entity+attribute memories → decide → persist memory, relationships, conflict events, decision logs`.

## 3. Decision-making methodology (rule-based, explainable)
Memories are keyed by **entity + attribute + context**. Values are compared after normalisation (case, punctuation, "LTS"/"version" tokens). **Confidence** = source reliability × 0.5 if the wording is hedged ("might", "possibly", "reportedly" …) — or a user-supplied override. Rules, evaluated against each existing memory:

| Rule | Outcome | Trigger |
|---|---|---|
| R0 | REJECT | validation failure (empty field, confidence ∉ [0,1], valid_until < valid_from, over-long value, unparseable text) |
| R1 | REJECT | same entity/attribute/value/context with overlapping validity (duplicate). Independent source ⇒ SUPPORTS link recorded |
| R2 | COEXIST | same entity+attribute, **different context** |
| R3 / R3B | COEXIST | non-overlapping validity periods / older "back-filled" fact (its validity is truncated, stored as history) |
| R4 | MODIFY | explicit "Correction:" matching exactly one current memory — updated in place, previous version kept |
| R5A / R5B | REPLACE | update wording (migrated, upgraded, now, promoted …) **or** explicit later valid-from with confidence ≥ existing |
| R6 | REVIEW_REQUIRED | same context, overlapping validity, different value, **no evidence of an update** (also: much weaker source claiming an update, temporal inconsistency, conflict with a pending memory, ambiguous correction) |
| R7 | REVIEW_REQUIRED | confidence < 0.50 — never auto-accepted as fact |
| R8 | ADD | nothing to compare with (a sixth, bookkeeping outcome in addition to the five required) |

Decision confidence = rule certainty × (0.5 + 0.5 × incoming confidence); the constants are in `memory_engine.RULES`. Nothing is random. Every comparison writes a `decision_logs` row (incoming, existing, outcome, rule, reason, confidence, source, timestamp, engine/human).

**Human review** (Conflict Center): *Approve incoming* (supersedes the conflicting memory, marks it HUMAN_VERIFIED), *Reject incoming*, or *Keep both*. All resolutions are logged with `decided_by = human`.

## 4. Temporal reasoning
Each memory has `created_at`, `updated_at`, `valid_from`, `valid_until`, `status`. A memory is valid on day *d* when `valid_from ≤ d < valid_until` (open-ended if `valid_until` is empty). REPLACE sets the old memory's `valid_until` to the new fact's `valid_from`, so *Server A / Python 3.10 (Jan)* → *3.12 (Mar)* answers February with 3.10 and April with 3.12. Supports current, historical, date-specific (`2025-02-01`, "March 5"), month-window ("in January") and future-dated queries (status `SCHEDULED` until its date arrives; the old fact stays current until then). Nothing is hard-deleted by the engine; "Delete" in the UI is a soft delete that keeps the row and its history.
*Month questions without a year* infer the year from the years in which the matching memories have dates (heuristic, shown in the explanation).

## 5. Provenance
Every memory stores its `source_id` (→ `sources`: name, type `user_input | demonstration | imported_json | system_generated`, description, reliability, verification status), the **original input text**, ingestion timestamp, confidence, and a **verification status** (`VERIFIED`, `UNVERIFIED`, `INFERRED`, `HUMAN_VERIFIED`). Hedged statements are always `UNVERIFIED`; system inferences stay `INFERRED`; only a human approval produces `HUMAN_VERIFIED`.

## 6. Database (SQLite via SQLAlchemy; auto-created at `data/memorymesh.db`)
`memories`, `sources`, `memory_relationships`, `conflict_events`, `decision_logs` (as required) plus `memory_versions` (snapshot of a memory before each MODIFY/edit/delete). Primary and foreign keys (enforced with `PRAGMA foreign_keys=ON`), CHECK constraints (confidence range, status/type vocabularies, `valid_until ≥ valid_from`, non-empty fields, no self-relationships), a UNIQUE constraint on relationships, and indexes on entity+attribute, status, source, context, relationship endpoints, conflict status and decision time.
Relationship types: `SUPERSEDES, CONTRADICTS, SUPPORTS, DEPENDS_ON, RELATED_TO` (automatic from decisions, or added manually in Memory Explorer).

## 7. Using the app
1. **Dashboard** – all metrics/charts are SQL aggregates over the live DB.
2. **Memory Explorer** – browse/filter (entity, context, source, status, valid-on date), inspect provenance, version history and relationships, add (natural-language **or** structured form), edit (previous version preserved), delete with confirmation, import JSON (`sample_import.json`).
3. **Conflict Center** – existing vs incoming, type, explanation, confidence, recommended action, resolve.
4. **Memory Graph** – PyVis; violet = entities, blue/amber/grey = memory status, red dashed = CONTRADICTS, grey = SUPERSEDES, violet = DEPENDS_ON, green = SUPPORTS, blue dotted = RELATED_TO. Rebuilt from SQLite on every render.
5. **Query Interface** – e.g. *What programming language does Server A currently use?* · *What version did Server A use in January?* · *Which memories contradict each other?* · *Show all historical information about Server A* · *Which memories have low confidence?* · *Which facts came from Monitoring Agent?* Shows answer, supporting memories, provenance, confidence, validity and *why* each memory was retrieved. Unknown entities or missing evidence yield "cannot answer reliably".
6. **Demonstration Lab** – six scenarios, each with **Run** / **Reset**, visible inputs, real engine decisions (PASS/FAIL against the expected outcome), retrieval and database assertions, resulting records, decision log, human-resolution buttons and a graph. Scenarios run in isolated sandbox databases (`data/sandbox_scenario_N.db`). A separate button rebuilds the main demo dataset.

Supported statement shapes (regex grammar): `X uses/runs/migrated to/upgraded to …` · `X has a <attr> of <value>` · `X's <attr> is <value>` · `X <attr words> is <value>` · `<Person> is/was promoted to <role>` · prefixes `Production|Development|Staging …` · `Correction:` · hedges.

## 8. Sample data
Built by feeding ~40 statements through the real engine: **12 entities, 36 memories, 8 sources, 21 relationships** (counts are printed by the Demonstration Lab), historical updates (Python, Ubuntu, Java, PostgreSQL, Go, RAM, a promotion), context-dependent facts (production/development/staging), 3 open contradictions/low-confidence items, a future-dated update, corrections, a rejected duplicate with a SUPPORTS link, and confidence from 0.23 to 0.95.

## 9. Testing & evaluation
`python -m pytest -q` → **56 tests** covering creation, parsing, duplicates, replacement, modification, coexistence, back-fill, contradictions, rejection/invalid input, human review, low confidence, historical/current/future validity, provenance, confidence, relationships, DB constraints, retrieval, refusal to fabricate, graph-from-DB, seed data, the six scenarios and the evaluation harness.

`python evaluation.py` runs a small hand-written, reproducible dataset (`tests/eval_dataset.json`: 30 conflict cases, 20 questions). Labels were fixed from domain judgement; 3 conflict cases are intentionally "hard" semantic ones. Results from the shipped run (`evaluation_results.json`):

| Metric | Result |
|---|---|
| Conflict detection precision | **0.875** (TP 14, FP 2) |
| Conflict detection recall | **0.933** (FN 1) |
| Conflict detection F1 | **0.903** |
| Exact decision accuracy | 0.900 (27/30); **1.000** on the 27 non-hard cases |
| Retrieval accuracy | **1.000** (20/20) |
| Historical-query accuracy | **1.000** (7/7) |

*Conflict* = the final statement genuinely contradicts/updates an existing memory; the engine "predicts" a conflict when it opens a conflict event against an existing memory. The 3 misses are real limitations: a paraphrased value ("daily" vs "every day") and a unit synonym ("32 GB" vs "32 gigabytes") are flagged as contradictions (false positives), and an entity alias ("Alice" vs "Alice Chen") is not linked (false negative). The dataset is small and written by the developer, so treat the 100 % retrieval numbers as a regression check, not a general benchmark.

## 10. Limitations
- Parsing is a fixed regex grammar over simple English sentences; complex or ambiguous text is rejected with guidance (use the structured form or JSON).
- No semantic understanding: synonyms, paraphrased values, units and entity aliases are not resolved. TF-IDF is lexical only.
- Attribute inference uses a small hand-written lexicon (languages, OSes, databases, web servers, roles).
- Retrieval intents are keyword-driven; unusual phrasing may fall through to "cannot answer reliably". Month questions with no year use a heuristic.
- Reliability/confidence values are simple, user-configurable numbers, not calibrated probabilities.
- Single-user local app (SQLite, no authentication or concurrent-edit handling). Deleting is soft.
- The evaluation set is small and self-authored.

## 11. Future improvements
Entity alias tables and value canonicalisation (units, synonyms); an optional local embedding model for true semantic similarity; user-defined attribute ontologies; calibrated source reliability learned from resolved reviews; multi-user review workflow; scheduled re-validation of aging facts; export/import of the full database.

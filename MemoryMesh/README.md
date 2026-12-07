# MemoryMesh

MemoryMesh is a local-first, explainable long-term memory prototype for **SNH-AI-03: Conflict-Aware Long-Term AI Memory**. It stores facts with context, source provenance, confidence, and validity intervals, then records an explicit decision whenever a new fact is submitted. Its decision engine uses deterministic Python rules; optional local TF-IDF supports retrieval ranking. It does not use generative AI or any network service at runtime.

## Run it

Requires Python 3.11+ and internet access for the initial dependency install. After dependencies are installed, the app and database work offline.

**macOS:** double-click `RUN_MAC.command` (or run `chmod +x RUN_MAC.command && ./RUN_MAC.command` in Terminal). If macOS blocks the file, right-click it and choose Open.

**Windows:** double-click `RUN_WINDOWS.bat`.

Both launchers create `.venv`, install `requirements.txt`, initialize `memorymesh.db`, seed sample records into an empty database, and start Streamlit at `http://localhost:8501`. To start manually: `python -m venv .venv`, activate it, `pip install -r requirements.txt`, then `streamlit run app.py`. Run tests with `pytest`.

## What it does

- **Memory Explorer:** browse and search facts; filter by entity, context, source, and status; add, version-correct, soft-delete, and inspect records; import JSON arrays with per-record decision results.
- **Conflict Center:** inspect both claims, source reliability, confidence, explanation, recommended action, and resolution status; approve, reject, or resolve a pending review.
- **Memory Graph:** PyVis view built from live database memories and stored relationships. Users can add all five supported relationship types with an explanation.
- **Query Interface:** local, time-aware retrieval with optional as-of date and context filters. It supports current facts, historical timelines, month-based lookups, conflicts, low-confidence evidence, and source/provenance questions, with exact keyword matching and a TF-IDF fallback.
- **Demonstration Lab:** executes six scenarios through the same decision engine; reset restores the reproducible sample corpus.
- **Dashboard:** aggregates actual memory, conflict, review, and decision-log records.

The dashboard is designed to introduce the project in a short presentation: it explains the five outcomes, shows a January-to-March version change, and links directly to the executable walkthrough. The lab explains each scenario before running it and then shows the engine's actual decisions and stored records.

To import, open **Memory Explorer → Import memories from JSON** and upload a JSON array or an object with a `memories` array. Each item requires `entity`, `attribute`, and `value`. Optional fields are `context`, `confidence`, `valid_from`, `valid_until`, and `original_input`. Dates use ISO format. Every imported row goes through the normal decision engine and is linked to an unverified `imported_json` source.

## Decision methodology

Entity, attribute, and context are normalized for key matching. Values are normalized to detect exact duplicates only when their validity intervals overlap. Invalid required fields, confidence outside `[0,1]`, and invalid validity intervals are rejected and the attempted input is retained in the decision audit. Same-key facts with non-overlapping contexts or dates coexist. A clear, higher-confidence incoming source (`confidence >= .85` against an existing value below .85), or a verified source, replaces an overlapping record and closes its validity interval. An explicitly marked correction can target a specific active memory even when its attribute or context changes; the prior record is preserved and linked as a version. Partial or backdated interval collisions go to review to avoid creating invalid histories. Otherwise, an overlapping incompatible claim is held for human review and linked by `CONTRADICTS`. Confidence below .5 and tentative wording also trigger review. Each outcome is logged with a reason, evidence references, confidence, source, and timestamp.

These are transparent heuristics, not learned inference. The app does not silently treat user supplied information as independently verified. Review approval retains a claim as active evidence; rejection marks it rejected; resolution supersedes the prior record with the incoming record.

## Temporal reasoning and provenance

Memory records keep `created_at`, `updated_at`, `valid_from`, `valid_until`, and status. Historical lookup selects the fact whose validity interval includes the requested date, including superseded facts. Supersession closes the old interval; it does not erase the old record. Each memory points to a source record containing source type, description, and verification status; the original submitted text and confidence are retained on the memory.

## Architecture and database

`app.py` provides the Streamlit UI. `memory_engine.py` handles decisions, explicit version corrections, relationship authoring, and human resolution; `temporal_engine.py` performs as-of queries; `retrieval_engine.py` selects current or historical evidence and ranks local matches; `graph_engine.py` reads the persisted graph; `seed_data.py` contains sample and scenario inputs. `database.py` creates the SQLite schema automatically.

SQLite tables: `memories`, `sources`, `memory_relationships`, `conflict_events`, and `decision_logs`, with primary and foreign keys, lookup indexes, and database checks for confidence, validity intervals, statuses, and relationship types. Existing local databases receive a data-preserving additive migration for incoming decision snapshots. Relationships supported and authorable in the UI are `SUPERSEDES`, `CONTRADICTS`, `SUPPORTS`, `DEPENDS_ON`, and `RELATED_TO`. The engine automatically creates supersession and contradiction edges when its rules decide those outcomes; users explicitly create support and dependency edges because those require domain judgment.

## Demonstrations

Open **Demonstration Lab**, select a scenario, and click **Run scenario**. It writes scenario inputs to SQLite and displays actual outcomes and resulting records. The six cases cover version replacement and historical dates, contextual coexistence, insufficiently supported contradictions, duplicate rejection, low confidence, and explicit correction. Click **Reset demonstration dataset** to restore sample data. A reset is destructive to local records in this app database.

The seeded corpus contains more than 30 facts across 10+ entities, five source records with varied source types, context-specific facts, historical updates, an unresolved contradiction, and varied confidence. It also seeds 10 `RELATED_TO` edges for production facts, alongside the version `SUPERSEDES` and contradiction relationships. Demo inputs are unverified by default; they are not presented as independently confirmed facts.

## Testing and evaluation

Run `pytest`. The tests cover creation and source provenance, duplicate rejection and its audit snapshot, replacement and as-of history, future-effective versions, correction of changed attributes and contexts, partial-interval review and resolution, context coexistence, contradiction and resolution, invalid input, low-confidence review, temporal query intent, all five relationship types, and all six live demonstration scenarios. Run `python evaluate.py` for a small reproducible smoke evaluation using `evaluation_dataset.json`; it creates an isolated temporary SQLite database.

On the included six decision cases, the current deterministic rules score conflict precision **1.00**, recall **1.00**, and F1 **1.00** (2 true positives, 0 false positives, 0 false negatives). Retrieval accuracy is **1.00** across one query, and historical query accuracy is **1.00** across one date-specific query. These are tiny smoke-set results, not broad accuracy claims or held-out benchmark estimates; changing the examples or rules can change them.

## Limitations and next steps

This is a compact hackathon implementation. Entity/attribute extraction is user-entered structured input or imported from JSON; the app does not parse arbitrary natural-language passages into fields. Query intent and month recognition use deterministic rules, and similarity is local TF-IDF rather than semantic understanding. Source reliability uses explicit verification status and fixed confidence thresholds rather than a learned calibration model. Dates should be entered as ISO dates in API usage. The Streamlit workflow is single-user and has no authentication or concurrent-write coordination. Human review actions are logged, but no reviewer identity is collected. Future work could add language-based extraction, source reliability calibration, multi-user audit identity, and benchmarked retrieval.

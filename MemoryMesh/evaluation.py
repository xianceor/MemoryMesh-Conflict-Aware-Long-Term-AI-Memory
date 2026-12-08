"""Reproducible evaluation of conflict detection and retrieval on tests/eval_dataset.json.

Conflict detection: a case is a *positive* when the final statement genuinely conflicts with an existing
memory (label `is_conflict`). The engine *predicts* a conflict when it opens a conflict event that references
an existing memory (UPDATE / CORRECTION / CONTRADICTION / ... events). Precision, recall and F1 are computed
from that confusion matrix. Exact decision accuracy is reported separately. Nothing here is hand-edited:
run `python evaluation.py` to regenerate evaluation_results.json.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from sqlalchemy import func, select

from database import ConflictEvent, init_db, make_engine, make_session_factory
from memory_engine import MemoryEngine
from retrieval_engine import RetrievalEngine

DATASET = Path(__file__).parent / "tests" / "eval_dataset.json"
EVAL_TODAY = date(2026, 6, 1)


def _load():
    return json.loads(DATASET.read_text())


def _setup_sources(eng, ds):
    for s in ds["sources"]:
        eng.get_or_create_source(s["name"], s["source_type"], "evaluation source", s["reliability"], s["verification"])


def _ingest(eng, st):
    vf = date.fromisoformat(st["valid_from"]) if st.get("valid_from") else None
    vu = date.fromisoformat(st["valid_until"]) if st.get("valid_until") else None
    return eng.ingest_text(st["text"], st.get("source"), vf, vu)


def evaluate_conflicts(ds=None) -> dict:
    ds = ds or _load()
    tp = fp = fn = tn = exact = 0
    rows = []
    for c in ds["conflict_cases"]:
        e = make_engine(None)
        init_db(e)
        with make_session_factory(e)() as s:
            eng = MemoryEngine(s, today=EVAL_TODAY)
            _setup_sources(eng, ds)
            res = None
            for i, st in enumerate(c["statements"]):
                before = s.scalar(select(func.count(ConflictEvent.id)).where(ConflictEvent.existing_memory_id.is_not(None))) or 0
                res = _ingest(eng, st)
                after = s.scalar(select(func.count(ConflictEvent.id)).where(ConflictEvent.existing_memory_id.is_not(None))) or 0
            predicted = after > before
        actual = c["is_conflict"]
        tp += predicted and actual
        fp += predicted and not actual
        fn += (not predicted) and actual
        tn += (not predicted) and not actual
        ok = res.decision == c["expected_decision"]
        exact += ok
        rows.append({"id": c["id"], "description": c["description"], "expected": c["expected_decision"], "got": res.decision,
                     "rule": res.rule_id, "conflict_expected": actual, "conflict_predicted": predicted, "decision_correct": ok,
                     "hard": c.get("hard", False)})
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    n = len(ds["conflict_cases"])
    easy = [x for x in rows if not x["hard"]]
    return {"cases": n, "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(f1, 3), "decision_accuracy": round(exact / n, 3),
            "decision_accuracy_excluding_hard_cases": round(sum(x["decision_correct"] for x in easy) / len(easy), 3), "rows": rows}


def evaluate_retrieval(ds=None) -> dict:
    ds = ds or _load()
    e = make_engine(None)
    init_db(e)
    rows = []
    with make_session_factory(e)() as s:
        eng = MemoryEngine(s, today=EVAL_TODAY)
        _setup_sources(eng, ds)
        for st in ds["retrieval_setup"]:
            _ingest(eng, st)
        ret = RetrievalEngine(s, today=EVAL_TODAY)
        for q in ds["retrieval_cases"]:
            r = ret.ask(q["question"])
            low = r.answer.lower()
            ok = (r.answerable == q["answerable"] and all(m.lower() in low for m in q["must_contain"])
                  and not any(m.lower() in low for m in q["must_not_contain"]))
            rows.append({"id": q["id"], "category": q["category"], "question": q["question"], "correct": ok,
                         "answerable_expected": q["answerable"], "answerable_got": r.answerable})
    hist = [x for x in rows if x["category"] == "historical"]
    return {"cases": len(rows), "retrieval_accuracy": round(sum(x["correct"] for x in rows) / len(rows), 3),
            "historical_cases": len(hist), "historical_query_accuracy": round(sum(x["correct"] for x in hist) / len(hist), 3),
            "rows": rows}


def run_all() -> dict:
    return {"conflict_detection": evaluate_conflicts(), "retrieval": evaluate_retrieval()}


if __name__ == "__main__":
    res = run_all()
    Path(__file__).with_name("evaluation_results.json").write_text(json.dumps(res, indent=1))
    c, r = res["conflict_detection"], res["retrieval"]
    print(f"Conflict detection over {c['cases']} cases: precision={c['precision']} recall={c['recall']} F1={c['f1']} "
          f"(TP={c['tp']} FP={c['fp']} FN={c['fn']} TN={c['tn']})")
    print(f"Exact decision accuracy={c['decision_accuracy']} (excluding hard semantic cases: {c['decision_accuracy_excluding_hard_cases']})")
    print(f"Retrieval accuracy={r['retrieval_accuracy']} over {r['cases']} questions; historical-query accuracy={r['historical_query_accuracy']} over {r['historical_cases']}")
    for x in c["rows"]:
        if not x["decision_correct"]:
            print("  decision mismatch:", x["id"], x["description"], "expected", x["expected"], "got", x["got"], x["rule"])
    for x in r["rows"]:
        if not x["correct"]:
            print("  retrieval miss:", x["id"], x["question"])

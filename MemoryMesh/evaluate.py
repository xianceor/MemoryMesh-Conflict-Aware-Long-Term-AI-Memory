"""Run a tiny reproducible smoke evaluation in an isolated temporary SQLite DB."""
import json, os, tempfile
from pathlib import Path
from datetime import datetime
tmp=Path(tempfile.mkdtemp(prefix="memorymesh-eval-"))
os.environ["MEMORYMESH_DB"]=str(tmp/"eval.db")
from database import init_db, SessionLocal
from seed_data import reset_demo_data, run_scenario
from retrieval_engine import retrieve
from temporal_engine import at_date

data=json.loads(Path(__file__).with_name("evaluation_dataset.json").read_text())
init_db(); tp=fp=fn=0
with SessionLocal() as s:
    reset_demo_data(s)
    for case in data["cases"]:
        result=run_scenario(s,case["scenario"])[-1]
        predicted=result["outcome"]=="REVIEW_REQUIRED"
        truth=case["expected_conflict"]
        tp+=predicted and truth; fp+=predicted and not truth; fn+=(not predicted) and truth
    precision=tp/(tp+fp) if tp+fp else 0.0
    recall=tp/(tp+fn) if tp+fn else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    ret=0
    for case in data["retrieval"]:
        ret+=case["contains"].lower() in retrieve(s,case["query"])["answer"].lower()
    hist=0
    for case in data["historical"]:
        rows=at_date(s,case["entity"],case["attribute"],datetime.fromisoformat(case["date"]))
        hist+=any(m.value==case["expected_value"] for m in rows)
print(json.dumps({"conflict_precision":precision,"conflict_recall":recall,"conflict_f1":f1,
                  "retrieval_accuracy":ret/len(data["retrieval"]),
                  "historical_query_accuracy":hist/len(data["historical"]),
                  "counts":{"tp":tp,"fp":fp,"fn":fn,"cases":len(data["cases"])}},indent=2))

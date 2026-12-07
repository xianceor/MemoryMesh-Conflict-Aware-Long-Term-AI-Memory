"""Reproducible demonstration dataset and six scenario runners."""
from datetime import datetime
from sqlalchemy import select, delete
from database import SessionLocal, Memory, Source, Relationship, ConflictEvent, DecisionLog, init_db
from memory_engine import add_memory, create_source

def dt(s): return datetime.fromisoformat(s)
def reset_demo_data(session=None):
    own=session is None; session=session or SessionLocal(); init_db()
    for cls in (DecisionLog,ConflictEvent,Relationship,Memory,Source): session.execute(delete(cls))
    session.flush()
    demos=[create_source(session,t,d,"verified") for t,d in [
      ("demonstration","Built-in demonstration corpus"),
      ("imported_json","Infrastructure inventory import"),
      ("user_input","Administrator supplied notes"),
      ("system_generated","Deployment manifest snapshot"),
      ("demonstration","Project and team sample records")]]
    for src in demos: src.verification_status="unverified"
    facts=[
      ("Server A","runtime","Python 3.10","production",.78,"2025-01-01"),("Server A","runtime","Python 3.12","production",.98,"2025-03-01"),
      ("Server B","operating system","Ubuntu 24.04","production",.95,"2025-02-01"),("Server C","database","PostgreSQL 16","production",.88,"2025-02-01"),
      ("Database","backup frequency","daily","production",.65,"2025-01-01"),("Database","backup frequency","weekly","production",.55,"2025-01-15"),
      ("Project Alpha","deadline","December 20","planning",.78,"2025-01-02"),("Project Alpha","owner","Mira Patel","general",.9,"2025-01-02"),
      ("Project Beta","status","in progress","general",.8,"2025-02-02"),("Employee Asha","role","Site Reliability Engineer","general",.94,"2025-01-01"),
      ("Employee Noah","role","Data Analyst","general",.93,"2025-01-03"),("Cluster East","region","ap-south-1","production",.96,"2025-01-01"),
      ("Cache service","engine","Redis 7.2","production",.85,"2025-01-05"),("API gateway","replicas","3","production",.86,"2025-01-06"),
      ("Storage bucket","encryption","AES-256","production",.91,"2025-01-07"),("Server D","runtime","Go 1.23","production",.91,"2025-01-08"),
      ("Analytics DB","engine","PostgreSQL 16","development",.84,"2025-01-09"),("Web app","framework","Django 5","production",.89,"2025-01-10"),
      ("Queue worker","engine","Celery","production",.79,"2025-01-11"),("Incident 42","severity","SEV-2","operations",.8,"2025-01-12"),
      ("Release 2.4","status","deployed","production",.87,"2025-01-13"),("Network","cidr","10.20.0.0/16","infrastructure",.92,"2025-01-14"),
      ("Monitoring","retention","30 days","production",.81,"2025-01-15"),("Project Gamma","deadline","January 30","planning",.52,"2025-01-16"),
      ("Employee Leo","team","Platform","general",.74,"2025-01-17"),("Server E","region","eu-west-1","production",.88,"2025-01-18"),
      ("Database replica","lag target","under 5 seconds","production",.7,"2025-01-19"),("Build system","tool","GitHub Actions","CI",.9,"2025-01-20"),
      ("Secrets store","provider","Vault","production",.88,"2025-01-21"),("Service mesh","enabled","yes","production",.77,"2025-01-22"),
      ("Server B","operating system","Ubuntu 22.04","staging",.88,"2025-01-01")]
    for i,(e,a,v,c,conf,date) in enumerate(facts):
        add_memory(session,e,a,v,c,demos[i % len(demos)],conf,dt(date),original_input=f"{e} {a}: {v}")
    # Seed useful visible graph structure: active facts within the production
    # environment are linked by shared operating context, in addition to the
    # automatically generated supersession and contradiction edges above.
    production=list(session.scalars(select(Memory).where(Memory.context=="production",Memory.status=="active").order_by(Memory.id)))
    related=0
    for left,right in zip(production,production[1:]):
        if left.entity==right.entity: continue
        session.add(Relationship(from_memory_id=left.id,to_memory_id=right.id,relation_type="RELATED_TO",
            explanation="Both facts describe the production environment."))
        related+=1
        if related>=10: break
    session.commit()
    if own: session.close()

def run_scenario(session, scenario):
    specs={
      "Version Update": [("Server A","runtime","Python 3.10","production",.8,"2025-01-01",False),("Server A","runtime","Python 3.12","production",.97,"2025-03-01",False)],
      "Contextual Coexistence": [("Server A","runtime","Python 3.12","production",.9,"2025-01-01",False),("Server A","runtime","Python 3.10","development",.9,"2025-01-01",False)],
      "Contradictory Information": [("Database","backup frequency","daily","production",.65,"2025-01-01",False),("Database","backup frequency","weekly","production",.55,"2025-01-15",False)],
      "Duplicate Detection": [("Server B","operating system","Ubuntu 24.04","production",.9,"2025-01-01",False),("Server B","operating system","Ubuntu 24.04","production",.9,"2025-01-02",False)],
      "Low Confidence": [("Server C","database","PostgreSQL 17","production",.3,"2025-01-01",False)],
      "Memory Modification": [("Project Alpha","deadline","December 20","planning",.7,"2025-01-01",False),("Project Alpha","deadline","December 22","planning",.95,"2025-01-03",True)]}
    # Make each run reproducible in a populated database. Replace only the
    # built-in sample or prior lab records for the exact fact keys this case uses.
    from sqlalchemy import delete
    specs_for_cleanup=specs[scenario]
    keys={(e.lower(),a.lower(),c.lower()) for e,a,v,c,conf,d,force in specs_for_cleanup}
    managed_sources={x.id for x in session.scalars(select(Source).where(Source.description.in_(
        ["Built-in demonstration corpus","Infrastructure inventory import",
         "Administrator supplied notes","Deployment manifest snapshot","Project and team sample records",
         f"Scenario: {scenario}"])))}
    candidates=[m for m in session.scalars(select(Memory)) if m.source_id in managed_sources and
        (m.entity.lower(),m.attribute.lower(),m.context.lower()) in keys]
    ids={m.id for m in candidates}
    if ids:
        session.execute(delete(ConflictEvent).where((ConflictEvent.incoming_memory_id.in_(ids)) | (ConflictEvent.existing_memory_id.in_(ids))))
        session.execute(delete(Relationship).where((Relationship.from_memory_id.in_(ids)) | (Relationship.to_memory_id.in_(ids))))
        session.execute(delete(DecisionLog).where((DecisionLog.incoming_memory_id.in_(ids)) | (DecisionLog.compared_memory_id.in_(ids))))
        for m in candidates: session.delete(m)
        session.flush()
    results=[]; source=create_source(session,"demonstration",f"Scenario: {scenario}","unverified")
    for e,a,v,c,conf,d,force in specs[scenario]:
        results.append(add_memory(session,e,a,v,c,source,conf,dt(d),original_input=("might be " if conf<.5 else "")+f"{e} {a}: {v}",force_update=force))
    session.commit(); return results

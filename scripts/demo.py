"""End-to-end demo covering the scenarios Librarian is designed for:

1. A brand-new document with nothing similar -> auto-ingested.
2. A purely additive follow-up -> low conflict score, ingested alongside.
3. A document that changes existing facts -> mid conflict score, flagged.
4. Two documents that directly contradict -> high conflict score, quarantined for review.
5. A submission accompanied by a context/changelog doc naming an authority -> auto-resolved.

Run: python scripts/demo.py
"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Use a scratch DB/collection so repeat runs don't accumulate state.
DEMO_DIR = Path(__file__).resolve().parents[1] / "data" / "demo"
if DEMO_DIR.exists():
    shutil.rmtree(DEMO_DIR)
os.environ["LIBRARIAN_DB_PATH"] = str(DEMO_DIR / "librarian.db")
os.environ["LIBRARIAN_CHROMA_PATH"] = str(DEMO_DIR / "chroma")
os.environ["LIBRARIAN_COLLECTION"] = "demo"
os.environ.setdefault("LIBRARIAN_LLM_PROVIDER", "mock")  # force heuristic provider for a no-API-key demo

from librarian.core.config import LibrarianConfig
from librarian.pipeline.ingest import LibrarianPipeline


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def show(result):
    print(f"-> status={result.document.status.value}  action={result.final_action}")
    print(f"   {result.message}")
    for c in result.conflicts:
        print(f"   conflict vs {c.existing_doc_id}: {c.classification.value} "
              f"score={c.conflict_score:.1f} action={c.action.value}")
        print(f"     reasoning: {c.reasoning}")


pipeline = LibrarianPipeline(LibrarianConfig())

section("1. Base document — Orders ERD v1")
erd_v1 = """
table: orders
customer_id: foreign key to customers.id
order_date: datetime
status: enum(pending, shipped, delivered, cancelled)
total_amount: decimal(10,2)
"""
r1 = pipeline.submit_document("Orders ERD v1", erd_v1)
show(r1)

section("2. Additive follow-up — adds a new field, changes nothing")
erd_additive = """
table: orders
customer_id: foreign key to customers.id
order_date: datetime
status: enum(pending, shipped, delivered, cancelled)
total_amount: decimal(10,2)
shipping_method: enum(standard, express, overnight)
"""
r2 = pipeline.submit_document("Orders ERD v1 - shipping addendum", erd_additive)
show(r2)
assert r2.document.status.value == "active"

section("3. Update — changes an existing field's definition")
erd_update = """
table: orders
customer_id: foreign key to customers.id
order_date: datetime
status: enum(pending, shipped, delivered, cancelled, refunded)
total_amount: decimal(12,2)
"""
r3 = pipeline.submit_document("Orders ERD v2 draft", erd_update)
show(r3)

section("4. Contradictory — conflicting redefinition of core fields")
erd_contradiction = """
table: orders
customer_id: foreign key to customers.id
order_date: date
status: enum(open, closed)
total_amount: integer
"""
r4 = pipeline.submit_document("Orders ERD (alt proposal)", erd_contradiction)
show(r4)

section("5. Contextual override — a changelog names an authority")
erd_v3 = """
table: orders
customer_id: foreign key to customers.id
order_date: datetime
status: enum(pending, shipped, delivered, cancelled, refunded, returned)
total_amount: decimal(12,2)
currency: char(3)
"""
r5 = pipeline.submit_document(
    "Orders ERD v3",
    erd_v3,
    context_texts=[
        "Changelog: Orders ERD v3 supersedes Orders ERD v2 draft. "
        "Orders ERD v2 draft is deprecated as of 2026-08-07 and should no longer be used."
    ],
)
show(r5)

section("Final library state")
for d in pipeline.list_documents():
    print(f"  [{d.status.value:15}] {d.title}")

section("Unresolved / quarantine queue")
for c in pipeline.list_quarantine():
    print(f"  {c.id}: {c.classification.value} score={c.conflict_score:.1f} action={c.action.value}")

print("\nDemo complete.")

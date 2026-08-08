"""Command-line interface for Librarian.

Examples:
    python -m librarian.cli ingest --title "ERD v2" --file erd_v2.txt
    python -m librarian.cli ingest --title "ERD v2" --file erd_v2.txt --context changelog.txt
    python -m librarian.cli list
    python -m librarian.cli list --status quarantined
    python -m librarian.cli quarantine
    python -m librarian.cli resolve cfl_abc123 --keep new
"""
from __future__ import annotations

import argparse
import sys

from librarian.core.config import DEFAULT_CONFIG
from librarian.core.models import DocumentStatus
from librarian.pipeline.ingest import LibrarianPipeline


def _print_ingest_result(result):
    print(f"\nDocument: {result.document.title} ({result.document.id})")
    print(f"Status:   {result.document.status.value}")
    print(f"Action:   {result.final_action}")
    print(f"Message:  {result.message}")
    if result.conflicts:
        print("\nConflicts detected:")
        for c in result.conflicts:
            print(f"  vs {c.existing_doc_id}  similarity={c.similarity:.2f}  "
                  f"classification={c.classification.value}  score={c.conflict_score:.1f}  action={c.action.value}")
            print(f"    reasoning: {c.reasoning}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="librarian")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Submit a document through the conflict-detection pipeline")
    p_ingest.add_argument("--title", required=True)
    p_ingest.add_argument("--file", required=True, help="Path to a text file with the document content")
    p_ingest.add_argument("--context", action="append", default=[], help="Path to a context file (repeatable)")

    p_list = sub.add_parser("list", help="List documents")
    p_list.add_argument("--status", choices=[s.value for s in DocumentStatus], default=None)

    sub.add_parser("quarantine", help="List unresolved conflicts / quarantined documents")

    p_resolve = sub.add_parser("resolve", help="Resolve a quarantined conflict")
    p_resolve.add_argument("conflict_id")
    p_resolve.add_argument("--keep", required=True, choices=["new", "existing"])
    p_resolve.add_argument("--note", default="")

    args = parser.parse_args(argv)
    pipeline = LibrarianPipeline(DEFAULT_CONFIG)

    if args.command == "ingest":
        with open(args.file) as f:
            content = f.read()
        context_texts = []
        for cpath in args.context:
            with open(cpath) as f:
                context_texts.append(f.read())
        result = pipeline.submit_document(title=args.title, content=content, context_texts=context_texts)
        _print_ingest_result(result)

    elif args.command == "list":
        status = DocumentStatus(args.status) if args.status else None
        for d in pipeline.list_documents(status):
            print(f"{d.id}  [{d.status.value:14}]  {d.title}")

    elif args.command == "quarantine":
        for c in pipeline.list_quarantine():
            print(f"{c.id}  new={c.new_doc_id}  existing={c.existing_doc_id}  "
                  f"{c.classification.value}  score={c.conflict_score:.1f}  action={c.action.value}")
            print(f"    {c.reasoning}")

    elif args.command == "resolve":
        pipeline.review_quarantine(args.conflict_id, keep=args.keep, note=args.note)
        print(f"Resolved {args.conflict_id}: kept {args.keep}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Batch document processor and report generator (Phase 3, P3-06 & P3-07).

Reads raw repositories from SQLite, runs DocumentProcessor on each record,
persists processed_text / processed_at / token_count WITHOUT ever modifying
raw_readme, and writes data/processed/processing_report.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from src.processing.config import ProcessingConfig
from src.processing.document_processor import DocumentProcessor, ProcessedDocument, RawDocument

logger = logging.getLogger(__name__)

_NOISE_CHECK_TERMS = (
    "https",
    "http",
    "www",
    "img",
    "badge",
    "shields",
    "div",
    "br",
    "span",
    "href",
    "src",
    "png",
    "svg",
    "gif",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_topics(topics_json: str | None) -> Tuple[str, ...]:
    if not topics_json:
        return ()
    try:
        parsed = json.loads(topics_json)
        if isinstance(parsed, list):
            return tuple(str(t) for t in parsed if isinstance(t, str) and t.strip())
    except ValueError:
        pass
    return ()


def _ensure_processing_columns(conn: sqlite3.Connection) -> None:
    """Safely add processed_at and token_count columns if absent (never touches raw_readme)."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(repositories)").fetchall()}
    with conn:
        if "processed_at" not in cols:
            conn.execute("ALTER TABLE repositories ADD COLUMN processed_at TEXT;")
        if "token_count" not in cols:
            conn.execute("ALTER TABLE repositories ADD COLUMN token_count INTEGER;")


def _summary_stats(values: List[int]) -> Dict[str, float | int]:
    if not values:
        return {"min": 0, "max": 0, "avg": 0.0}
    return {
        "min": min(values),
        "max": max(values),
        "avg": round(sum(values) / len(values), 2),
    }


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run_batch_processing(
    config: ProcessingConfig,
    *,
    processor: DocumentProcessor | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    force: bool = False,
    process_fn: Callable[[RawDocument], ProcessedDocument] | None = None,
) -> Dict[str, Any]:
    """Process raw SQLite documents idempotently and produce processing_report.json."""
    if not config.db_path.is_file():
        raise FileNotFoundError(f"Database not found: {config.db_path}")

    started_at = _utc_now_iso()
    start_mono = time.monotonic()

    doc_processor = processor or DocumentProcessor(config)
    run_one = process_fn or doc_processor.process

    conn = sqlite3.connect(str(config.db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")

    try:
        if not dry_run:
            _ensure_processing_columns(conn)

        sql = """
            SELECT doc_id, repo_id, name, description, topics_json, raw_readme
            FROM repositories
        """
        if not force:
            sql += " WHERE processed_text IS NULL"
        sql += " ORDER BY doc_id ASC"
        if limit is not None:
            sql += " LIMIT ?"
            rows = conn.execute(sql, (limit,)).fetchall()
        else:
            rows = conn.execute(sql).fetchall()

        total_read = len(rows)
        status_counts: Dict[str, int] = {"ok": 0, "too_short": 0, "empty": 0}
        flagged_docs: List[Dict[str, Any]] = []
        failed_docs: List[Dict[str, Any]] = []

        raw_chars: List[int] = []
        cleaned_chars: List[int] = []
        raw_tokens: List[int] = []
        final_tokens: List[int] = []
        term_counter: Counter[str] = Counter()
        updates: List[Tuple[str, str, int, int]] = []

        processed_at = _utc_now_iso()

        for row in rows:
            doc_id = int(row["doc_id"])
            repo_id = int(row["repo_id"])
            try:
                raw_doc = RawDocument(
                    doc_id=doc_id,
                    repo_id=repo_id,
                    name=str(row["name"] or ""),
                    description=str(row["description"] or ""),
                    topics=_parse_topics(row["topics_json"]),
                    raw_readme=str(row["raw_readme"] or ""),
                )
                result = run_one(raw_doc)
            except Exception as exc:  # isolate single-document failures
                logger.error(
                    "Failed processing doc_id=%d repo_id=%d: %s",
                    doc_id,
                    repo_id,
                    exc,
                )
                failed_docs.append(
                    {"doc_id": doc_id, "repo_id": repo_id, "error": f"{type(exc).__name__}: {exc}"}
                )
                continue

            status_counts[result.status] = status_counts.get(result.status, 0) + 1
            if result.status != "ok":
                flagged_docs.append(
                    {
                        "doc_id": doc_id,
                        "repo_id": repo_id,
                        "status": result.status,
                        "token_count": result.processed_token_count,
                        "warnings": list(result.warnings),
                    }
                )

            raw_chars.append(result.raw_char_count)
            cleaned_chars.append(result.cleaned_char_count)
            raw_tokens.append(result.raw_token_count)
            final_tokens.append(result.processed_token_count)
            term_counter.update(result.tokens)

            updates.append(
                (result.processed_text, processed_at, result.processed_token_count, doc_id)
            )

        if not dry_run and updates:
            with conn:
                conn.executemany(
                    """
                    UPDATE repositories
                    SET processed_text = ?, processed_at = ?, token_count = ?
                    WHERE doc_id = ?
                    """,
                    updates,
                )

        # Quick DB integrity check for processed columns
        integrity = None
        if not dry_run:
            total_in_db = int(conn.execute("SELECT COUNT(*) FROM repositories").fetchone()[0])
            null_processed = int(
                conn.execute("SELECT COUNT(*) FROM repositories WHERE processed_text IS NULL").fetchone()[0]
            )
            empty_raw = int(
                conn.execute(
                    "SELECT COUNT(*) FROM repositories WHERE raw_readme IS NULL OR TRIM(raw_readme) = ''"
                ).fetchone()[0]
            )
            integrity = {
                "total_in_db": total_in_db,
                "null_processed_text": null_processed,
                "empty_raw_readme": empty_raw,
            }
    finally:
        conn.close()

    finished_at = _utc_now_iso()
    elapsed = round(time.monotonic() - start_mono, 2)

    top_30 = [{"term": term, "count": count} for term, count in term_counter.most_common(30)]
    suspicious_noise = {term: term_counter.get(term, 0) for term in _NOISE_CHECK_TERMS}

    report: Dict[str, Any] = {
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_seconds": elapsed,
        "dry_run": dry_run,
        "force": force,
        "limit": limit,
        "total_read": total_read,
        "total_succeeded": len(updates),
        "total_failed": len(failed_docs),
        "status_counts": status_counts,
        "flagged_documents": flagged_docs,
        "failed_documents": failed_docs,
        "corpus_stats": {
            "raw_char_count": _summary_stats(raw_chars),
            "cleaned_char_count": _summary_stats(cleaned_chars),
            "tokens_before_stopwords": _summary_stats(raw_tokens),
            "tokens_after_stopwords": _summary_stats(final_tokens),
            "unique_vocabulary_size": len(term_counter),
        },
        "top_30_terms": top_30,
        "noise_term_check": suspicious_noise,
        "integrity_check": integrity,
        "config": config.to_dict(),
    }

    _write_json(config.report_path, report)
    logger.info("Processing report written to %s", config.report_path)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CoreSearchEngine Document Processor (Phase 3)")
    parser.add_argument("--db", type=Path, default=None, help="SQLite database path override")
    parser.add_argument("--report", type=Path, default=None, help="JSON report path override")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N documents")
    parser.add_argument("--dry-run", action="store_true", help="Process without updating SQLite")
    parser.add_argument("--force", action="store_true", help="Re-process even if processed_text exists")
    parser.add_argument("--verbose", action="store_true", help="Enable DEBUG logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    config = ProcessingConfig()
    if args.db is not None:
        config = replace(config, db_path=args.db)
    if args.report is not None:
        config = replace(config, report_path=args.report)

    report = run_batch_processing(
        config,
        limit=args.limit,
        dry_run=args.dry_run,
        force=args.force,
    )

    top_preview = ", ".join(f"{x['term']}({x['count']})" for x in report["top_30_terms"][:15])
    print(
        f"Done | read={report['total_read']} | succeeded={report['total_succeeded']} "
        f"| failed={report['total_failed']} | flagged={len(report['flagged_documents'])} "
        f"| vocab={report['corpus_stats']['unique_vocabulary_size']} "
        f"| elapsed={report['elapsed_seconds']}s"
    )
    print(f"Top 15 terms: {top_preview}")
    print(f"Report: {config.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
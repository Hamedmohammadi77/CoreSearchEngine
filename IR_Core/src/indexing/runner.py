"""CLI runner and mathematical integrity verifier for the Inverted Index (Phase 4, P4-07).

Reads processed_text from the Phase 2/3 SQLite database in READ-ONLY mode so
raw_readme and processed_text are never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sqlite3
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.indexing.config import SUPPORTED_IDF_FORMULAS, IndexConfig
from src.indexing.index_builder import IndexBuilder
from src.indexing.index_model import ProcessedIndexInput
from src.indexing.index_store import IndexNotBuiltError, _read_meta, save_index
from src.indexing.schema import open_index_connection
from src.indexing.statistics import compute_avgdl, compute_content_sha256, compute_idf

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_source_documents(source_db_path: Path) -> Tuple[List[ProcessedIndexInput], str]:
    """Read (doc_id, repo_id, processed_text) strictly read-only and compute snapshot SHA-256."""
    if not source_db_path.is_file():
        raise FileNotFoundError(f"Source database not found: {source_db_path}")

    uri = f"{source_db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT doc_id, repo_id, processed_text
            FROM repositories
            ORDER BY doc_id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    docs: List[ProcessedIndexInput] = []
    digest_pairs: List[Tuple[int, str]] = []

    for row in rows:
        text = str(row["processed_text"] or "")
        repo_id = int(row["repo_id"])
        docs.append(
            ProcessedIndexInput(
                doc_id=int(row["doc_id"]),
                repo_id=repo_id,
                processed_text=text,
            )
        )
        digest_pairs.append((repo_id, compute_content_sha256(text)))

    digest = hashlib.sha256()
    for repo_id, sha in sorted(digest_pairs, key=lambda x: x[0]):
        digest.update(f"{repo_id}:{sha}\n".encode("utf-8"))
    return docs, digest.hexdigest()


def verify_index(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Verify all mathematical and referential invariants of the persisted SQLite index."""
    errors: List[str] = []

    try:
        meta = _read_meta(conn)
    except IndexNotBuiltError as exc:
        return {"ok": False, "errors": [str(exc)]}

    actual_docs = int(conn.execute("SELECT COUNT(*) FROM doc_stats").fetchone()[0])
    actual_terms = int(conn.execute("SELECT COUNT(*) FROM terms").fetchone()[0])
    actual_tokens = int(
        conn.execute("SELECT COALESCE(SUM(doc_length), 0) FROM doc_stats").fetchone()[0]
    )
    actual_postings = int(conn.execute("SELECT COUNT(*) FROM postings").fetchone()[0])
    expected_avgdl = compute_avgdl(actual_tokens, actual_docs)

    if meta.total_docs != actual_docs:
        errors.append(f"total_docs mismatch: meta={meta.total_docs} actual={actual_docs}")
    if meta.total_terms != actual_terms:
        errors.append(f"total_terms mismatch: meta={meta.total_terms} actual={actual_terms}")
    if meta.total_tokens != actual_tokens:
        errors.append(f"total_tokens mismatch: meta={meta.total_tokens} actual={actual_tokens}")
    if not math.isclose(meta.avgdl, expected_avgdl, rel_tol=1e-9, abs_tol=1e-9):
        errors.append(f"avgdl mismatch: meta={meta.avgdl} expected={expected_avgdl}")

    # Check df == COUNT(postings) and idf == formula(N, df)
    df_mismatches = 0
    idf_mismatches = 0
    orphan_terms = 0
    term_rows = conn.execute(
        """
        SELECT t.term_id, t.term, t.df, t.idf, COUNT(p.doc_id) AS real_df
        FROM terms t
        LEFT JOIN postings p ON p.term_id = t.term_id
        GROUP BY t.term_id
        """
    ).fetchall()
    for row in term_rows:
        stored_df = int(row["df"])
        real_df = int(row["real_df"])
        if stored_df == 0 or real_df == 0:
            orphan_terms += 1
        if stored_df != real_df:
            df_mismatches += 1
        expected_idf = compute_idf(meta.total_docs, real_df, formula=meta.idf_formula)
        if not math.isclose(float(row["idf"]), expected_idf, rel_tol=1e-9, abs_tol=1e-9):
            idf_mismatches += 1

    if orphan_terms:
        errors.append(f"orphan_terms found: {orphan_terms}")
    if df_mismatches:
        errors.append(f"df mismatches found: {df_mismatches}")
    if idf_mismatches:
        errors.append(f"idf mismatches found: {idf_mismatches}")

    # Check doc_length == SUM(tf)
    doc_len_mismatches = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT d.doc_id, d.doc_length, COALESCE(SUM(p.tf), 0) AS real_len
                FROM doc_stats d
                LEFT JOIN postings p ON p.doc_id = d.doc_id
                GROUP BY d.doc_id
                HAVING d.doc_length != real_len
            )
            """
        ).fetchone()[0]
    )
    if doc_len_mismatches:
        errors.append(f"doc_length mismatches found: {doc_len_mismatches}")

    # Check orphan postings (works even if foreign_keys were disabled externally)
    orphan_postings = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM postings p
            WHERE NOT EXISTS (SELECT 1 FROM terms t WHERE t.term_id = p.term_id)
               OR NOT EXISTS (SELECT 1 FROM doc_stats d WHERE d.doc_id = p.doc_id)
            """
        ).fetchone()[0]
    )
    if orphan_postings:
        errors.append(f"orphan_postings found: {orphan_postings}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "checked": {
            "total_docs": actual_docs,
            "total_terms": actual_terms,
            "total_tokens": actual_tokens,
            "total_postings": actual_postings,
            "avgdl": round(expected_avgdl, 4),
            "df_mismatches": df_mismatches,
            "idf_mismatches": idf_mismatches,
            "doc_length_mismatches": doc_len_mismatches,
            "orphan_terms": orphan_terms,
            "orphan_postings": orphan_postings,
        },
    }


def collect_index_stats(conn: sqlite3.Connection, db_path: Path) -> Dict[str, Any]:
    """Collect summary statistics, top-20 highest-DF terms, and rare-term sample."""
    meta = _read_meta(conn)
    total_postings = int(conn.execute("SELECT COUNT(*) FROM postings").fetchone()[0])
    len_row = conn.execute(
        "SELECT COALESCE(MIN(doc_length), 0) AS mn, COALESCE(MAX(doc_length), 0) AS mx FROM doc_stats"
    ).fetchone()

    top_df_rows = conn.execute(
        "SELECT term, df, idf FROM terms ORDER BY df DESC, term ASC LIMIT 20"
    ).fetchall()
    rare_rows = conn.execute(
        "SELECT term, df, idf FROM terms WHERE df = 1 ORDER BY term ASC LIMIT 10"
    ).fetchall()

    return {
        "total_docs": meta.total_docs,
        "total_terms": meta.total_terms,
        "total_postings": total_postings,
        "total_tokens": meta.total_tokens,
        "avgdl": round(meta.avgdl, 4),
        "min_doc_length": int(len_row["mn"]),
        "max_doc_length": int(len_row["mx"]),
        "idf_formula": meta.idf_formula,
        "schema_version": meta.schema_version,
        "built_at": meta.built_at,
        "source_dataset_sha256": meta.source_dataset_sha256,
        "db_size_bytes": db_path.stat().st_size if db_path.is_file() else 0,
        "top_20_df_terms": [
            {"term": str(r["term"]), "df": int(r["df"]), "idf": round(float(r["idf"]), 6)}
            for r in top_df_rows
        ],
        "sample_rare_terms": [
            {"term": str(r["term"]), "df": int(r["df"]), "idf": round(float(r["idf"]), 6)}
            for r in rare_rows
        ],
    }


def run_rebuild(config: IndexConfig) -> Dict[str, Any]:
    """Perform a full build, atomic save, integrity verification, and report write."""
    started_at = _utc_now_iso()
    start_mono = time.monotonic()

    docs, source_sha = _load_source_documents(config.source_db_path)
    build_result = IndexBuilder(config).build(docs, source_dataset_sha256=source_sha)

    conn = open_index_connection(config.index_db_path)
    try:
        save_index(conn, build_result.index)
        integrity = verify_index(conn)
        stats = collect_index_stats(conn, config.index_db_path)
    finally:
        conn.close()

    elapsed = round(time.monotonic() - start_mono, 2)

    report: Dict[str, Any] = {
        "started_at": started_at,
        "finished_at": _utc_now_iso(),
        "elapsed_seconds": elapsed,
        "source_documents_read": len(docs),
        "skipped_documents_count": len(build_result.skipped_documents),
        "skipped_documents": [
            {"doc_id": s.doc_id, "repo_id": s.repo_id, "reason": s.reason}
            for s in build_result.skipped_documents
        ],
        "stats": stats,
        "integrity_check": integrity,
        "config": config.to_dict(),
    }

    _write_json(config.report_path, report)
    logger.info("Index report written to %s", config.report_path)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CoreSearchEngine Inverted Index Builder (Phase 4)")
    parser.add_argument("--rebuild", action="store_true", help="Full rebuild from Phase 3 processed_text")
    parser.add_argument("--verify", action="store_true", help="Run integrity checks on existing index DB")
    parser.add_argument("--stats", action="store_true", help="Print stats of existing index DB")
    parser.add_argument("--source-db", type=Path, default=None, help="Source SQLite DB (read-only)")
    parser.add_argument("--db-path", type=Path, default=None, help="Output index SQLite DB path")
    parser.add_argument("--report", type=Path, default=None, help="Output JSON report path")
    parser.add_argument(
        "--idf-formula",
        choices=SUPPORTED_IDF_FORMULAS,
        default=None,
        help="IDF formula to store in terms.idf",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    config = IndexConfig()
    if args.source_db is not None:
        config = replace(config, source_db_path=args.source_db)
    if args.db_path is not None:
        config = replace(config, index_db_path=args.db_path)
    if args.report is not None:
        config = replace(config, report_path=args.report)
    if args.idf_formula is not None:
        config = replace(config, idf_formula=args.idf_formula)

    if not (args.rebuild or args.verify or args.stats):
        args.rebuild = True

    if args.rebuild:
        report = run_rebuild(config)
        st = report["stats"]
        ok = report["integrity_check"]["ok"]
        size_mb = st["db_size_bytes"] / (1024 * 1024)
        top_preview = ", ".join(f"{x['term']}({x['df']})" for x in st["top_20_df_terms"][:10])
        print(
            f"Done | N={st['total_docs']} | vocab={st['total_terms']} "
            f"| postings={st['total_postings']} | avgdl={st['avgdl']} "
            f"| db={size_mb:.2f}MB | verify_ok={ok} | elapsed={report['elapsed_seconds']}s"
        )
        print(f"Top 10 DF terms: {top_preview}")
        print(f"Report: {config.report_path}")
        return 0 if ok else 1

    conn = open_index_connection(config.index_db_path)
    try:
        if args.verify:
            result = verify_index(conn)
            print(json.dumps(result, indent=2))
            if not result["ok"]:
                return 1
        if args.stats:
            print(json.dumps(collect_index_stats(conn, config.index_db_path), indent=2))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
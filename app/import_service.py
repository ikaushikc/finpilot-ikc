"""FinPilotAI — PDF import pipeline.

Responsibilities
----------------
- Scan the data folder for PDF files not yet in processed_statements.
- Parse new PDFs, persist transactions and account summaries, and record
  the import result.
- Prevent duplicates using SHA-256 file hashes — not filenames, which can
  change without altering content.

Architectural decision: this module is the single place that coordinates
parser + database.  main.py and the Streamlit UI call only the three public
functions here; they never touch parser.py or the database helpers directly.
That keeps the import logic testable in isolation.
"""
from pathlib import Path

from database import (
    backfill_checking,
    calculate_file_hash,
    create_account_summaries_table,
    create_database,
    create_processed_statements_table,
    get_processed_statements,
    is_pdf_processed,
    mark_pdf_processed,
    migrate_add_account_columns,
    save_account_summary,
    save_dataframe_to_db,
)
from parser import parse_pdf

DATA_DIR = Path(__file__).parent.parent / "data"


def _ensure_tables() -> None:
    """Guarantee all required tables and schema migrations exist."""
    create_database()
    create_processed_statements_table()
    migrate_add_account_columns()
    backfill_checking()
    create_account_summaries_table()


# ── Public API ────────────────────────────────────────────────────────────────

def scan_for_new_pdfs(data_dir: Path = DATA_DIR) -> list[Path]:
    """Return PDF paths in data_dir whose content has not been imported yet.

    Uses file hashes (not filenames) so:
    - A renamed copy of an already-imported file is detected as a duplicate.
    - A genuinely new file with an old-looking name is still imported.

    Returns a list of Path objects, sorted by filename for deterministic order.
    """
    _ensure_tables()
    new_pdfs = []
    for pdf_path in sorted(data_dir.glob("*.pdf")):
        file_hash = calculate_file_hash(pdf_path)
        if not is_pdf_processed(file_hash):
            new_pdfs.append(pdf_path)
    return new_pdfs


def import_pdf_if_new(pdf_path: Path) -> dict:
    """Parse and import a single PDF if its content is not already in the DB.

    Detects account type automatically from PDF header text, saves
    transactions with account_type / account_name tags, and writes the
    account summary (balance, credit limit, APR, etc.) to account_summaries.

    Investment accounts are detected and skipped — their summary is still
    recorded so the dashboard can show they were seen.

    Returns a result dict:
    {
        "filename":          str,
        "status":            "success" | "duplicate" | "failed" | "skipped",
        "account_type":      str,
        "account_name":      str,
        "confidence":        str,
        "inserted":          int,
        "skipped":           int,
        "transaction_count": int,
        "error":             str,   # only present on "failed"
    }
    """
    _ensure_tables()
    filename  = pdf_path.name
    file_hash = calculate_file_hash(pdf_path)

    if is_pdf_processed(file_hash):
        return {
            "filename":          filename,
            "status":            "duplicate",
            "account_type":      "",
            "account_name":      "",
            "confidence":        "",
            "inserted":          0,
            "skipped":           0,
            "transaction_count": 0,
        }

    try:
        df, account_summary = parse_pdf(pdf_path)
        account_type = account_summary.get("account_type", "unknown")
        account_name = account_summary.get("account_name", "")
        confidence   = account_summary.get("confidence",   "low")

        # Always save the account summary even for skipped/empty files
        save_account_summary(account_summary)

        # Investment accounts — skip transaction parsing
        if account_summary.get("skip"):
            mark_pdf_processed(filename, file_hash, 0, "success")
            return {
                "filename":          filename,
                "status":            "skipped",
                "account_type":      account_type,
                "account_name":      account_name,
                "confidence":        confidence,
                "inserted":          0,
                "skipped":           0,
                "transaction_count": 0,
            }

        transaction_count = len(df)

        if df.empty:
            mark_pdf_processed(filename, file_hash, 0, "success")
            return {
                "filename":          filename,
                "status":            "success",
                "account_type":      account_type,
                "account_name":      account_name,
                "confidence":        confidence,
                "inserted":          0,
                "skipped":           0,
                "transaction_count": 0,
            }

        counts = save_dataframe_to_db(df)
        mark_pdf_processed(filename, file_hash, transaction_count, "success")

        return {
            "filename":          filename,
            "status":            "success",
            "account_type":      account_type,
            "account_name":      account_name,
            "confidence":        confidence,
            "inserted":          counts["inserted"],
            "skipped":           counts["skipped"],
            "transaction_count": transaction_count,
        }

    except Exception as exc:
        mark_pdf_processed(filename, file_hash, 0, "failed")
        return {
            "filename":          filename,
            "status":            "failed",
            "account_type":      "",
            "account_name":      "",
            "confidence":        "",
            "inserted":          0,
            "skipped":           0,
            "transaction_count": 0,
            "error":             str(exc),
        }


def auto_import_new_pdfs(data_dir: Path = DATA_DIR) -> list[dict]:
    """Scan data_dir and import every PDF not yet processed.

    Returns a list of result dicts (one per file found), including duplicates
    and failures so the caller can display a full pipeline status report.
    """
    new_pdfs = scan_for_new_pdfs(data_dir)
    return [import_pdf_if_new(pdf) for pdf in new_pdfs]

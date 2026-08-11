import hashlib
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd



DB_PATH = Path(__file__).parent.parent / "database" / "finpilot.db"


def _get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(exist_ok=True)
    return sqlite3.connect(DB_PATH)


def create_database():
    """Create the transactions table if it does not exist."""
    conn = _get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            date        TEXT    NOT NULL,
            description TEXT    NOT NULL,
            amount      REAL    NOT NULL,
            category    TEXT    NOT NULL,
            source_file TEXT    NOT NULL,
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(date, description, amount, source_file)
        )
    """)
    conn.commit()
    conn.close()


def migrate():
    """
    Drop the old transactions table (wrong column names, extra column)
    and recreate it with the schema that matches the parser DataFrame.
    Any existing rows are discarded — run only when safe to do so.
    """
    conn = _get_conn()
    conn.execute("DROP TABLE IF EXISTS transactions")
    conn.commit()
    conn.close()
    create_database()
    print("Migration complete.")


def save_dataframe_to_db(df: pd.DataFrame) -> dict:
    """Persist a transactions DataFrame to SQLite.

    Duplicate rows (same date + description + amount + source_file) are
    silently skipped via INSERT OR IGNORE.  Includes account_type and
    account_name columns when present in the DataFrame.

    Returns a dict with 'inserted' and 'skipped' counts.
    """
    conn = _get_conn()
    inserted = 0
    skipped  = 0

    has_account = "account_type" in df.columns

    for _, row in df.iterrows():
        if has_account:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO transactions
                    (date, description, amount, category, source_file,
                     account_type, account_name)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["date"].strftime("%Y-%m-%d"),
                    row["description"],
                    float(row["amount"]),
                    row["category"],
                    row["source_file"],
                    row.get("account_type"),
                    row.get("account_name"),
                ),
            )
        else:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO transactions
                    (date, description, amount, category, source_file)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    row["date"].strftime("%Y-%m-%d"),
                    row["description"],
                    float(row["amount"]),
                    row["category"],
                    row["source_file"],
                ),
            )
        if cur.rowcount == 1:
            inserted += 1
        else:
            skipped += 1

    conn.commit()
    conn.close()
    return {"inserted": inserted, "skipped": skipped}


def get_transactions_df() -> pd.DataFrame:
    """Return all transactions as a DataFrame.

    Includes account_type and account_name columns (NULL for rows imported
    before the multi-account migration; use backfill_checking() to populate
    those).
    """
    conn = _get_conn()
    df = pd.read_sql_query(
        """
        SELECT date, description, amount, category, source_file,
               account_type, account_name
        FROM   transactions
        ORDER  BY date
        """,
        conn,
    )
    conn.close()
    df["date"]   = pd.to_datetime(df["date"])
    df["amount"] = df["amount"].astype(float)
    return df


# ── processed_statements table ────────────────────────────────────────────────

def create_processed_statements_table() -> None:
    """Create the processed_statements tracking table if it does not exist."""
    conn = _get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS processed_statements (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            filename          TEXT    NOT NULL,
            file_hash         TEXT    NOT NULL UNIQUE,
            transaction_count INTEGER NOT NULL DEFAULT 0,
            processed_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            status            TEXT    NOT NULL DEFAULT 'success'
        )
    """)
    conn.commit()
    conn.close()


def calculate_file_hash(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's binary content.

    SHA-256 guarantees that two files with identical content produce the
    same hash, regardless of filename or upload time.  This is the key used
    to detect duplicates before parsing.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_pdf_processed(file_hash: str) -> bool:
    """Return True if this file hash already has a successful import record."""
    conn = _get_conn()
    row = conn.execute(
        "SELECT 1 FROM processed_statements WHERE file_hash = ? AND status = 'success'",
        (file_hash,),
    ).fetchone()
    conn.close()
    return row is not None


def mark_pdf_processed(
    filename: str,
    file_hash: str,
    transaction_count: int,
    status: str = "success",
) -> None:
    """Insert or update the import record for a PDF.

    Uses an UPSERT so that a failed import can be retried and the record
    updated to 'success' without changing its original id.

    status values: 'success' | 'failed' | 'duplicate'
    """
    conn = _get_conn()
    conn.execute(
        """
        INSERT INTO processed_statements (filename, file_hash, transaction_count, status)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(file_hash) DO UPDATE SET
            filename          = excluded.filename,
            transaction_count = excluded.transaction_count,
            processed_at      = CURRENT_TIMESTAMP,
            status            = excluded.status
        """,
        (filename, file_hash, transaction_count, status),
    )
    conn.commit()
    conn.close()


def get_processed_statements() -> pd.DataFrame:
    """Return all processed_statements rows as a DataFrame, newest first."""
    conn = _get_conn()
    df = pd.read_sql_query(
        "SELECT id, filename, file_hash, transaction_count, processed_at, status "
        "FROM processed_statements ORDER BY processed_at DESC",
        conn,
    )
    conn.close()
    return df


def delete_processed_statement(file_hash: str) -> None:
    """Remove a processed_statements record so the file can be re-imported.

    Does NOT delete the file from disk or its transactions from the DB.
    After calling this, scan_for_new_pdfs() will treat the file as new and
    import_pdf_if_new() will re-parse it with the latest detection logic.
    """
    conn = _get_conn()
    conn.execute(
        "DELETE FROM processed_statements WHERE file_hash = ?", (file_hash,)
    )
    conn.commit()
    conn.close()


# ── knowledge_documents table ─────────────────────────────────────────────────

def hash_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of raw bytes.

    Used for upload dedup — Streamlit delivers file bytes, not a path.
    The equivalent for on-disk files is calculate_file_hash(path).
    """
    return hashlib.sha256(data).hexdigest()


def create_knowledge_documents_table() -> None:
    """Create the knowledge_documents tracking table if it does not exist.

    Schema notes
    ------------
    file_hash UNIQUE — single-user dedup key.  For multi-user, replace with
    a UNIQUE(user_id, file_hash) constraint and add:
        user_id TEXT REFERENCES users(id)
    so each user gets their own dedup namespace.

    indexed_at is NULL until status reaches "Indexed"; set by mark_document_status.
    """
    conn = _get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS knowledge_documents (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            filename       TEXT    NOT NULL,
            file_hash      TEXT    NOT NULL UNIQUE,
            document_type  TEXT    NOT NULL,
            status         TEXT    NOT NULL DEFAULT 'Pending',
            chunk_count    INTEGER NOT NULL DEFAULT 0,
            indexed_at     TIMESTAMP,
            error_message  TEXT
        )
    """)
    conn.commit()
    conn.close()


def is_document_indexed(file_hash: str) -> bool:
    """Return True if this hash already has a successful Indexed record."""
    conn = _get_conn()
    row = conn.execute(
        "SELECT 1 FROM knowledge_documents WHERE file_hash = ? AND status = 'Indexed'",
        (file_hash,),
    ).fetchone()
    conn.close()
    return row is not None


def mark_document_status(
    filename: str,
    file_hash: str,
    document_type: str,
    status: str,
    chunk_count: int = 0,
    error_message: str | None = None,
) -> None:
    """Insert or update the knowledge document record (UPSERT on file_hash).

    status values : 'Pending' | 'Indexed' | 'Failed' | 'Duplicate'

    indexed_at is set to CURRENT_TIMESTAMP only when status = 'Indexed' so
    that Failed/Duplicate records don't claim a false index date.
    """
    indexed_at = "CURRENT_TIMESTAMP" if status == "Indexed" else "NULL"
    conn = _get_conn()
    conn.execute(
        f"""
        INSERT INTO knowledge_documents
            (filename, file_hash, document_type, status, chunk_count, indexed_at, error_message)
        VALUES (?, ?, ?, ?, ?, {indexed_at}, ?)
        ON CONFLICT(file_hash) DO UPDATE SET
            filename      = excluded.filename,
            document_type = excluded.document_type,
            status        = excluded.status,
            chunk_count   = excluded.chunk_count,
            indexed_at    = {indexed_at},
            error_message = excluded.error_message
        """,
        (filename, file_hash, document_type, status, chunk_count, error_message),
    )
    conn.commit()
    conn.close()


def get_knowledge_documents() -> pd.DataFrame:
    """Return all knowledge_documents rows as a DataFrame, newest-indexed first."""
    conn = _get_conn()
    df = pd.read_sql_query(
        """
        SELECT id, filename, file_hash, document_type, status, chunk_count,
               indexed_at, error_message
        FROM   knowledge_documents
        ORDER  BY COALESCE(indexed_at, '0') DESC
        """,
        conn,
    )
    conn.close()
    return df


def delete_document_record(file_hash: str) -> None:
    """Permanently remove a knowledge document record by its content hash."""
    conn = _get_conn()
    conn.execute(
        "DELETE FROM knowledge_documents WHERE file_hash = ?",
        (file_hash,),
    )
    conn.commit()
    conn.close()


# ── Multi-account schema migration ───────────────────────────────────────────

def migrate_add_account_columns() -> None:
    """Add account_type and account_name columns to transactions if absent.

    SQLite does not support IF NOT EXISTS on ALTER TABLE, so we catch the
    OperationalError that fires when the column already exists.  Safe to call
    on every startup.
    """
    conn = _get_conn()
    for col in ("account_type TEXT", "account_name TEXT"):
        try:
            conn.execute(f"ALTER TABLE transactions ADD COLUMN {col}")
        except sqlite3.OperationalError:
            pass  # column already exists
    conn.commit()
    conn.close()


def backfill_checking(
    account_name: str = "Chase Checking",
) -> int:
    """Set account_type / account_name on rows that pre-date the migration.

    Only touches rows where account_type IS NULL so it is safe to call
    repeatedly.  Returns the number of rows updated.
    """
    conn = _get_conn()
    cur = conn.execute(
        """
        UPDATE transactions
        SET    account_type = 'checking',
               account_name = ?
        WHERE  account_type IS NULL
        """,
        (account_name,),
    )
    conn.commit()
    conn.close()
    return cur.rowcount


# ── account_summaries table ───────────────────────────────────────────────────

def create_account_summaries_table() -> None:
    """Create the account_summaries table if it does not exist.

    One row per imported PDF.  Stores the snapshot values printed on the
    statement cover page: balance, credit limit, minimum payment, APR, etc.
    These answer questions the transactions table cannot ("what is my
    Sapphire balance?") because balances are statement-level facts, not
    transaction-level facts.
    """
    conn = _get_conn()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS account_summaries (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            account_name      TEXT    NOT NULL,
            account_type      TEXT    NOT NULL,
            account_last4     TEXT,
            statement_date    TEXT,
            balance           REAL,
            available_balance REAL,
            credit_limit      REAL,
            minimum_payment   REAL,
            payment_due_date  TEXT,
            apr               REAL,
            source_file       TEXT    NOT NULL UNIQUE,
            created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    conn.close()


def save_account_summary(summary: dict) -> None:
    """Insert or replace an account summary row (keyed on source_file)."""
    conn = _get_conn()
    conn.execute(
        """
        INSERT INTO account_summaries
            (account_name, account_type, account_last4, statement_date,
             balance, available_balance, credit_limit, minimum_payment,
             payment_due_date, apr, source_file)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_file) DO UPDATE SET
            account_name      = excluded.account_name,
            account_type      = excluded.account_type,
            account_last4     = excluded.account_last4,
            statement_date    = excluded.statement_date,
            balance           = excluded.balance,
            available_balance = excluded.available_balance,
            credit_limit      = excluded.credit_limit,
            minimum_payment   = excluded.minimum_payment,
            payment_due_date  = excluded.payment_due_date,
            apr               = excluded.apr,
            created_at        = CURRENT_TIMESTAMP
        """,
        (
            summary.get("account_name"),
            summary.get("account_type"),
            summary.get("account_last4"),
            summary.get("statement_date"),
            summary.get("balance"),
            summary.get("available_balance"),
            summary.get("credit_limit"),
            summary.get("minimum_payment"),
            summary.get("payment_due_date"),
            summary.get("apr"),
            summary.get("source_file"),
        ),
    )
    conn.commit()
    conn.close()


def get_account_summaries() -> pd.DataFrame:
    """Return all account summary rows, newest statement first."""
    conn = _get_conn()
    df = pd.read_sql_query(
        """
        SELECT account_name, account_type, account_last4, statement_date,
               balance, available_balance, credit_limit, minimum_payment,
               payment_due_date, apr, source_file, created_at
        FROM   account_summaries
        ORDER  BY COALESCE(statement_date, '0') DESC
        """,
        conn,
    )
    conn.close()
    return df


if __name__ == "__main__":
    create_database()
    create_processed_statements_table()
    create_knowledge_documents_table()
    migrate_add_account_columns()
    create_account_summaries_table()

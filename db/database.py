"""
db/database.py

Cloud database layer using Supabase (PostgreSQL).
Falls back to local SQLite automatically if Supabase is not configured,
so the project always works even during development/offline testing.

Two ways to talk to Supabase:
  1. supabase-py  (REST API via SUPABASE_URL + SUPABASE_KEY)  <- primary
  2. psycopg2     (direct PostgreSQL via SUPABASE_DB_URL)      <- fallback
  3. SQLite       (local file, offline fallback)
"""

import json
import os
import sys
import sqlite3
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ---------------------------------------------------------------------------
# Detect which backend to use
# ---------------------------------------------------------------------------
SQLITE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jobs.db")

def _use_supabase():
    return bool(config.SUPABASE_URL and config.SUPABASE_KEY)

def _use_postgres():
    return bool(config.SUPABASE_DB_URL)

# ---------------------------------------------------------------------------
# Supabase REST API backend (supabase-py)
# ---------------------------------------------------------------------------
def _get_supabase_client():
    from supabase import create_client
    return create_client(config.SUPABASE_URL, config.SUPABASE_KEY)


def _ensure_table_supabase():
    """
    Creates the jobs table in Supabase if it doesn't exist.
    Run this SQL once in your Supabase SQL Editor:

    CREATE TABLE IF NOT EXISTS jobs (
        id          BIGSERIAL PRIMARY KEY,
        title       TEXT,
        company     TEXT,
        location    TEXT,
        description TEXT,
        salary      TEXT,
        url         TEXT,
        source      TEXT,
        posted_date TEXT,
        skills_json TEXT,
        inserted_at TIMESTAMPTZ DEFAULT NOW()
    );
    """
    pass  # Table must be created manually in Supabase SQL Editor (see docstring above)


def _save_supabase(df: pd.DataFrame):
    client = _get_supabase_client()

    # Clear existing rows then insert fresh batch.
    # Use a condition that always matches (id >= 0) so delete() doesn't
    # silently no-op due to missing filter requirements on some clients.
    try:
        del_result = client.table("jobs").delete().gte("id", 0).execute()
        deleted_count = len(del_result.data) if del_result.data else 0
        print(f"[Supabase] Cleared {deleted_count} old rows.")
    except Exception as e:
        print(f"[Supabase] WARNING: delete failed ({e}). "
              f"Old rows may not have been cleared — check RLS policies.")

    records = df.to_dict(orient="records")
    batch_size = 500
    for i in range(0, len(records), batch_size):
        client.table("jobs").insert(records[i:i+batch_size]).execute()
    print(f"[Supabase] Saved {len(records)} jobs.")


def _load_supabase() -> pd.DataFrame:
    client = _get_supabase_client()
    response = client.table("jobs").select("*").execute()
    rows = response.data or []
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Direct PostgreSQL backend (psycopg2 via SUPABASE_DB_URL)
# ---------------------------------------------------------------------------
def _save_postgres(df: pd.DataFrame):
    from sqlalchemy import create_engine
    engine = create_engine(config.SUPABASE_DB_URL)
    out = df.copy()
    out.to_sql("jobs", engine, if_exists="replace", index=False)
    print(f"[PostgreSQL] Saved {len(df)} jobs.")


def _load_postgres() -> pd.DataFrame:
    from sqlalchemy import create_engine
    engine = create_engine(config.SUPABASE_DB_URL)
    return pd.read_sql("SELECT * FROM jobs", engine)


# ---------------------------------------------------------------------------
# SQLite fallback backend
# ---------------------------------------------------------------------------
def _save_sqlite(df: pd.DataFrame):
    conn = sqlite3.connect(SQLITE_PATH)
    df.to_sql("jobs", conn, if_exists="replace", index=False)
    conn.close()
    print(f"[SQLite] Saved {len(df)} jobs to {SQLITE_PATH}.")


def _load_sqlite() -> pd.DataFrame:
    if not os.path.exists(SQLITE_PATH):
        return pd.DataFrame()
    conn = sqlite3.connect(SQLITE_PATH)
    try:
        df = pd.read_sql("SELECT * FROM jobs", conn)
    except Exception:
        df = pd.DataFrame()
    finally:
        conn.close()
    return df


# ---------------------------------------------------------------------------
# Public API — called by pipeline.py and dashboard/app.py
# ---------------------------------------------------------------------------
def save_jobs(df: pd.DataFrame, replace: bool = True):
    """
    Saves processed jobs DataFrame to whichever backend is configured.
    The 'skills' column (list) is JSON-encoded before saving.
    """
    out = df.copy()
    out["skills_json"] = out["skills"].apply(lambda s: json.dumps(s or []))
    out = out.drop(columns=["skills"], errors="ignore")

    if _use_supabase():
        print("[DB] Using Supabase REST API...")
        _save_supabase(out)
    elif _use_postgres():
        print("[DB] Using direct PostgreSQL connection...")
        _save_postgres(out)
    else:
        print("[DB] Supabase not configured — using local SQLite fallback.")
        _save_sqlite(out)


def load_jobs() -> pd.DataFrame:
    """
    Loads jobs from whichever backend is configured and decodes
    the skills_json column back into a Python list under 'skills'.
    """
    if _use_supabase():
        df = _load_supabase()
    elif _use_postgres():
        df = _load_postgres()
    else:
        df = _load_sqlite()

    if df.empty:
        return df

    if "skills_json" in df.columns:
        df["skills"] = df["skills_json"].apply(
            lambda s: json.loads(s) if isinstance(s, str) else []
        )
        df = df.drop(columns=["skills_json", "id", "inserted_at"], errors="ignore")

    return df


if __name__ == "__main__":
    backend = "Supabase" if _use_supabase() else ("PostgreSQL" if _use_postgres() else "SQLite")
    print(f"Active backend: {backend}")

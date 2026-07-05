"""
pipeline.py

Main orchestration script for the Real-Time Job Market Analyzer.

Workflow:
  1. Collect raw job postings (live from Remotive/Adzuna, or from the
     bundled sample CSV if --offline is used / live sources are unreachable).
  2. Run NLP skill extraction on each job description.
  3. Store the processed dataset in SQLite (db/jobs.db) for the dashboard.

Run this script periodically (e.g. via cron, Windows Task Scheduler, or the
`schedule` library) to keep the dashboard data fresh -- this is what makes
the system "real-time".

Usage:
    python pipeline.py              # tries live sources, falls back to sample
    python pipeline.py --offline    # uses bundled sample_jobs.csv only
"""

import argparse
import os
import pandas as pd

import config
from nlp.skill_extractor import SkillExtractor
from db.database import save_jobs


def load_sample_data() -> pd.DataFrame:
    return pd.read_csv(config.SAMPLE_JOBS_CSV)


def load_india_data() -> pd.DataFrame:
    india_path = os.path.join(config.DATA_DIR, "india_jobs.csv")
    if os.path.exists(india_path):
        return pd.read_csv(india_path)
    return pd.DataFrame()


def collect_live_data(include_india: bool = True) -> pd.DataFrame:
    from scraper.job_scraper import collect_all_jobs
    jobs = collect_all_jobs(use_remotive=True, use_adzuna=True)
    if not jobs:
        raise RuntimeError("No jobs returned from live sources.")
    df = pd.DataFrame(jobs)

    # Always include the curated India dataset alongside live global data,
    # since Remotive is remote-only and Adzuna India requires paid-tier
    # credentials for full coverage. This guarantees India representation.
    if include_india:
        india_df = load_india_data()
        if not india_df.empty:
            df = pd.concat([df, india_df], ignore_index=True)
            print(f"Added {len(india_df)} India job postings.")

    # Remotive returns overlapping results across keyword searches
    # (e.g. a "data scientist" job also matches "machine learning").
    # Dedupe by job URL (most reliable unique identifier), falling back
    # to title+company if URL is missing.
    before = len(df)
    if "url" in df.columns and df["url"].notna().any():
        df = df.drop_duplicates(subset=["url"], keep="first")
    df = df.drop_duplicates(subset=["title", "company", "location"], keep="first")
    removed = before - len(df)
    if removed:
        print(f"Removed {removed} duplicate postings.")

    return df.reset_index(drop=True)


def run_pipeline(offline: bool = False) -> pd.DataFrame:
    if offline:
        print("Running in OFFLINE mode - using bundled sample + India data.")
        df = pd.concat([load_sample_data(), load_india_data()], ignore_index=True)
        df = df.drop_duplicates(subset=["title", "company", "location"], keep="first")
    else:
        try:
            print("Attempting to fetch live job postings...")
            df = collect_live_data(include_india=True)
        except Exception as exc:
            print(f"Live fetch failed ({exc}). Falling back to sample data.")
            df = pd.concat([load_sample_data(), load_india_data()], ignore_index=True)
            df = df.drop_duplicates(subset=["title", "company", "location"], keep="first")

    # Final safety-net dedup regardless of source path taken above
    df = df.drop_duplicates(subset=["title", "company", "location"], keep="first").reset_index(drop=True)

    print(f"Processing {len(df)} job postings with NLP skill extractor...")
    extractor = SkillExtractor()
    df["skills"] = df["description"].fillna("").apply(
        lambda text: list(extractor.extract(text).keys())
    )

    print("Saving to database...")
    save_jobs(df, replace=True)
    print(f"Done. {len(df)} jobs stored successfully.")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the job market data pipeline.")
    parser.add_argument("--offline", action="store_true",
                         help="Use bundled sample data instead of live scraping.")
    args = parser.parse_args()
    run_pipeline(offline=args.offline)

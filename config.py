"""
config.py
Central configuration for the Real-Time Job Market Analyzer.

Supabase credentials are loaded from a .env file (never hardcode them).
Copy .env.example to .env and fill in your Supabase values.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Supabase (PostgreSQL cloud database)
# ---------------------------------------------------------------------------
SUPABASE_URL      = os.environ.get("SUPABASE_URL", "")       # https://xxxx.supabase.co
SUPABASE_KEY      = os.environ.get("SUPABASE_KEY", "")       # anon/public key
SUPABASE_DB_URL   = os.environ.get("SUPABASE_DB_URL", "")    # postgresql://postgres:<password>@...

# ---------------------------------------------------------------------------
# Job source settings
# ---------------------------------------------------------------------------
REMOTIVE_API_URL   = "https://remotive.com/api/remote-jobs"

ADZUNA_APP_ID  = os.environ.get("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.environ.get("ADZUNA_APP_KEY", "")
ADZUNA_COUNTRY = "in"
ADZUNA_API_URL = f"https://api.adzuna.com/v1/api/jobs/{ADZUNA_COUNTRY}/search/1"

SEARCH_KEYWORDS    = ["data analyst", "data scientist", "python developer", "machine learning"]
RESULTS_PER_KEYWORD = 25

# ---------------------------------------------------------------------------
# Scraping
# ---------------------------------------------------------------------------
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; JobMarketAnalyzer/1.0)"
}
REQUEST_TIMEOUT = 15
REQUEST_DELAY   = 1.5

# ---------------------------------------------------------------------------
# Sample / offline data
# ---------------------------------------------------------------------------
SAMPLE_JOBS_CSV = os.path.join(DATA_DIR, "sample_jobs.csv")

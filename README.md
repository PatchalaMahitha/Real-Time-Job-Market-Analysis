# Real-Time Job Market Analyzer

An AI-powered platform that collects job postings, extracts in-demand
skills using NLP, analyzes hiring trends with ML, and presents everything
in an interactive Streamlit dashboard — with personalized course
recommendations to close skill gaps.

---

## 1. Features

- **Multi-source job collection**: Remotive API (free, no key) + optional
  Adzuna API + a generic BeautifulSoup template for static job boards.
- **NLP skill extraction**: detects 150+ skills, tools, frameworks,
  certifications, qualifications, and soft skills from raw job descriptions.
- **ML trend analysis**: top in-demand skills, skill demand by location,
  salary distribution parsing, and unsupervised job-category clustering
  (TF-IDF + KMeans).
- **Interactive dashboard**: Streamlit + Plotly + WordCloud visualizations.
- **Personalized learning paths**: compares your current skills against
  market demand and recommends specific courses/certifications.
- **Persistent storage**: SQLite database via SQLAlchemy.

---

## 2. Project Structure

```
job_market_analyzer/
├── config.py                # All settings: API keys, search terms, paths
├── pipeline.py               # Orchestrates scrape -> NLP -> ML -> DB
├── requirements.txt
├── data/
│   └── sample_jobs.csv       # Offline sample dataset (works with no internet)
├── db/
│   └── database.py           # SQLite read/write layer
├── scraper/
│   └── job_scraper.py        # Remotive, Adzuna, generic HTML scraper
├── nlp/
│   ├── skills_db.py           # Skill taxonomy (150+ skills/categories)
│   └── skill_extractor.py     # Regex/keyword-based skill extraction
├── ml/
│   ├── trend_analyzer.py      # Top skills, salary parsing, clustering
│   └── recommender.py         # Course recommendations for skill gaps
└── dashboard/
    └── app.py                 # Streamlit dashboard (the UI)
```

---

## 3. Prerequisites

- Python 3.10+ (3.11 recommended)
- pip
- Internet access (only needed for live scraping — the project works fully
  offline using the bundled sample dataset)
- (Optional) Free API credentials from [Adzuna](https://developer.adzuna.com/)
  if you want regional job data beyond remote listings

---

## 4. Step-by-Step Setup

### Step 1 — Get the project files
Place the `job_market_analyzer/` folder anywhere on your machine, then
open a terminal inside it.

### Step 2 — Create a virtual environment (recommended)
```bash
python -m venv venv

# Activate it
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate            # Windows
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — (Optional) Download the spaCy English model
Only needed if you set `use_spacy=True` in `SkillExtractor` for extra
text-cleaning:
```bash
python -m spacy download en_core_web_sm
```

### Step 5 — (Optional) Configure Adzuna API credentials
Sign up at https://developer.adzuna.com/, then set environment variables:
```bash
export ADZUNA_APP_ID="your_app_id"      # macOS/Linux
export ADZUNA_APP_KEY="your_app_key"

set ADZUNA_APP_ID=your_app_id           # Windows
set ADZUNA_APP_KEY=your_app_key
```
If you skip this, the pipeline automatically falls back to Remotive +
sample data.

### Step 6 — Run the data pipeline
This collects job postings, runs NLP skill extraction, and saves
everything into `db/jobs.db`.

```bash
# Offline mode (uses bundled sample_jobs.csv - always works)
python pipeline.py --offline

# Live mode (tries Remotive/Adzuna, falls back to sample data on failure)
python pipeline.py
```

### Step 7 — Launch the dashboard
```bash
streamlit run dashboard/app.py
```
This opens a browser tab (default: http://localhost:8501) with the full
interactive dashboard.

### Step 8 — Keep data "real-time"
For continuously fresh data, schedule `pipeline.py` to run periodically:

**Linux/macOS (cron)** — run every hour:
```bash
crontab -e
# add this line:
0 * * * * cd /path/to/job_market_analyzer && /path/to/venv/bin/python pipeline.py
```

**Windows (Task Scheduler)**: create a basic task that runs
`python pipeline.py` on an hourly trigger.

**Python `schedule` library** (run as a background process):
```python
import schedule, time
from pipeline import run_pipeline

schedule.every(1).hours.do(run_pipeline)
while True:
    schedule.run_pending()
    time.sleep(60)
```

---

## 5. How It Works

1. **Collection** (`scraper/job_scraper.py`): pulls job postings from the
   Remotive API and optionally Adzuna. A generic BeautifulSoup template is
   included for static job boards — adapt the CSS selectors to the target
   site and **check its robots.txt / Terms of Service** before scraping.

2. **NLP Processing** (`nlp/skill_extractor.py` + `nlp/skills_db.py`): each
   job description is scanned against a curated taxonomy of skills,
   technologies, certifications, and qualifications using compiled regex
   patterns with word-boundary matching (so "r" doesn't match inside
   "developer", etc.).

3. **ML Analysis** (`ml/trend_analyzer.py`):
   - **Top skills**: frequency counts across all postings, broken down by
     category.
   - **Skill demand by location**: groups skill frequencies by location for
     heatmaps.
   - **Salary parsing**: extracts numeric ranges from free-text salary
     fields (handles `$80,000 - $100,000`, `12 - 18 LPA`, etc.).
   - **Job clustering**: TF-IDF vectorizes job titles and applies KMeans to
     surface emerging role categories.

4. **Recommendations** (`ml/recommender.py`): compares a user's
   self-reported skills against the top in-demand skills in the current
   dataset and suggests targeted courses for the gaps.

5. **Dashboard** (`dashboard/app.py`): Streamlit app tying it all together
   with Plotly charts, a word cloud, filters, and the recommendation tool.

---

## 6. Extending the Project

- **Add more job sources**: write a new function in `job_scraper.py`
  following the `_empty_job()` schema, then add it to `collect_all_jobs()`.
- **Expand the skill taxonomy**: add new terms to the relevant lists in
  `nlp/skills_db.py` — no other code changes needed.
- **Swap SQLite for PostgreSQL**: change the connection string in
  `db/database.py` (`create_engine(...)`) — SQLAlchemy handles the rest.
- **Add trend-over-time charts**: change `save_jobs(..., replace=False)`
  to append snapshots with a timestamp column, then chart skill frequency
  over time in the dashboard.
- **Improve the recommender**: replace the static `COURSE_CATALOG` dict in
  `ml/recommender.py` with a live call to a course-provider API.

---

## 7. Troubleshooting

- **"No data found in the database yet"**: run `python pipeline.py
  --offline` first, or click "Refresh job data now" in the sidebar.
- **Live scraping returns nothing**: check your internet connection; the
  pipeline automatically falls back to sample data.
- **`ModuleNotFoundError`**: make sure you're running commands from the
  project root (`job_market_analyzer/`) so relative imports resolve, and
  that your virtual environment is activated.
- **WordCloud/Matplotlib import errors on some systems**: install system
  build tools (`sudo apt-get install build-essential` on Debian/Ubuntu) or
  use `pip install --only-binary :all: wordcloud`.

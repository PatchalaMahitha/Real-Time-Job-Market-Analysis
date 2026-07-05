# Supabase Setup Guide

Follow these steps to connect this project to a free Supabase cloud database.

---

## Step 1 — Create a Free Supabase Account
1. Go to https://supabase.com and click **Start your project**
2. Sign up with GitHub (recommended — links nicely for your resume)
3. Create a **New Project**:
   - Give it a name: `job-market-analyzer`
   - Set a strong database password (save this — you'll need it)
   - Choose a region close to you (e.g. `South Asia (Mumbai)` for India)
4. Wait ~2 minutes for the project to spin up

---

## Step 2 — Create the Jobs Table
1. In your Supabase dashboard, click **SQL Editor** in the left sidebar
2. Click **New query** and paste this SQL:

```sql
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
```

3. Click **Run** (or press Ctrl+Enter)
4. You should see "Success. No rows returned."

---

## Step 3 — Get Your API Credentials
1. In your Supabase dashboard, go to **Settings → API**
2. Copy:
   - **Project URL** → looks like `https://abcdefgh.supabase.co`
   - **anon public** key → long string starting with `eyJ...`

3. Go to **Settings → Database**
4. Scroll to **Connection string → URI** and copy it
   - Looks like: `postgresql://postgres:[YOUR-PASSWORD]@db.abcdefgh.supabase.co:5432/postgres`
   - Replace `[YOUR-PASSWORD]` with the password you set in Step 1

---

## Step 4 — Create Your .env File
In your project folder (`job_market_analyzer/`), create a file called `.env`:

```
SUPABASE_URL=https://your-project-id.supabase.co
SUPABASE_KEY=your-anon-public-key-here
SUPABASE_DB_URL=postgresql://postgres:your-password@db.your-project-id.supabase.co:5432/postgres
```

Replace the values with what you copied in Step 3.

---

## Step 5 — Install New Dependencies
```powershell
pip install supabase==2.5.0 psycopg2-binary==2.9.9 python-dotenv==1.0.1
```

Or install everything fresh:
```powershell
pip install -r requirements.txt
```

---

## Step 6 — Run the Pipeline
```powershell
python pipeline.py --offline
```

You should see:
```
[DB] Using Supabase REST API...
[Supabase] Saved 15 jobs.
Done. 15 jobs stored in Supabase.
```

---

## Step 7 — Verify Data in Supabase
1. Go to your Supabase dashboard → **Table Editor**
2. Click the `jobs` table
3. You should see 15 rows of job data — your dashboard is now cloud-powered!

---

## Step 8 — Launch the Dashboard
```powershell
streamlit run dashboard/app.py
```

The sidebar will show:
```
🟢 Connected to Supabase (Cloud PostgreSQL)
```

---

## Pushing to GitHub (Resume-Ready)

```powershell
git init
git add .
git commit -m "Initial commit: Real-Time Job Market Analyzer with Supabase"
git remote add origin https://github.com/your-username/job-market-analyzer.git
git push -u origin main
```

**Important:** The `.gitignore` already excludes `.env` so your secret
keys are never pushed to GitHub. Anyone cloning your repo just needs to
create their own `.env` with their own Supabase credentials.

---

## What This Looks Like on Your Resume / GitHub

Your GitHub repo will show:
- Python · NLP · Machine Learning · Supabase · PostgreSQL
- Streamlit dashboard
- Real-time data pipeline
- Cloud database integration
- REST API consumption (Remotive, Adzuna)

That's a strong, well-rounded project that demonstrates both data science
and software engineering skills.

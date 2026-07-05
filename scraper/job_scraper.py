"""
scraper/job_scraper.py

Collects job postings from multiple sources:

1. Remotive API (free, no key) - real remote job listings worldwide.
2. Adzuna API (optional, requires free API credentials) - regional jobs
   including India, US, UK, etc.
3. Generic HTML scraper template using BeautifulSoup - adapt the selectors
   to any job board's HTML structure (use responsibly, respect robots.txt
   and each site's Terms of Service).

Each source returns a list of dicts with a common schema:
{
    "title": str,
    "company": str,
    "location": str,
    "description": str,
    "salary": str | None,
    "url": str,
    "source": str,
    "posted_date": str | None,
}
"""

import time
import requests
from bs4 import BeautifulSoup

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


COMMON_FIELDS = ["title", "company", "location", "description",
                 "salary", "url", "source", "posted_date"]


def _empty_job(**overrides):
    job = {field: None for field in COMMON_FIELDS}
    job.update(overrides)
    return job


# ---------------------------------------------------------------------------
# 1. Remotive API
# ---------------------------------------------------------------------------
def fetch_remotive_jobs(search_terms=None, limit_per_term=25):
    """
    Fetch remote job listings from the Remotive public API.
    https://remotive.com/api/remote-jobs?search=python
    """
    search_terms = search_terms or config.SEARCH_KEYWORDS
    all_jobs = []

    for term in search_terms:
        try:
            resp = requests.get(
                config.REMOTIVE_API_URL,
                params={"search": term, "limit": limit_per_term},
                headers=config.REQUEST_HEADERS,
                timeout=config.REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("jobs", []):
                all_jobs.append(_empty_job(
                    title=item.get("title"),
                    company=item.get("company_name"),
                    location=item.get("candidate_required_location"),
                    description=BeautifulSoup(
                        item.get("description", ""), "html.parser"
                    ).get_text(separator=" ", strip=True),
                    salary=item.get("salary") or None,
                    url=item.get("url"),
                    source="Remotive",
                    posted_date=item.get("publication_date"),
                ))
        except requests.RequestException as exc:
            print(f"[Remotive] Error fetching '{term}': {exc}")

        time.sleep(config.REQUEST_DELAY)

    return all_jobs


# ---------------------------------------------------------------------------
# 2. Adzuna API (optional - requires credentials)
# ---------------------------------------------------------------------------
def fetch_adzuna_jobs(search_terms=None, results_per_term=25):
    """
    Fetch job listings from the Adzuna API. Requires ADZUNA_APP_ID and
    ADZUNA_APP_KEY to be set (see config.py / environment variables).
    Returns an empty list if credentials are missing.
    """
    if not config.ADZUNA_APP_ID or not config.ADZUNA_APP_KEY:
        print("[Adzuna] Skipped - no API credentials configured.")
        return []

    search_terms = search_terms or config.SEARCH_KEYWORDS
    all_jobs = []

    for term in search_terms:
        try:
            resp = requests.get(
                config.ADZUNA_API_URL,
                params={
                    "app_id": config.ADZUNA_APP_ID,
                    "app_key": config.ADZUNA_APP_KEY,
                    "what": term,
                    "results_per_page": results_per_term,
                    "content-type": "application/json",
                },
                headers=config.REQUEST_HEADERS,
                timeout=config.REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("results", []):
                salary_min = item.get("salary_min")
                salary_max = item.get("salary_max")
                salary = None
                if salary_min and salary_max:
                    salary = f"{salary_min:.0f} - {salary_max:.0f}"

                all_jobs.append(_empty_job(
                    title=item.get("title"),
                    company=(item.get("company") or {}).get("display_name"),
                    location=(item.get("location") or {}).get("display_name"),
                    description=item.get("description"),
                    salary=salary,
                    url=item.get("redirect_url"),
                    source="Adzuna",
                    posted_date=item.get("created"),
                ))
        except requests.RequestException as exc:
            print(f"[Adzuna] Error fetching '{term}': {exc}")

        time.sleep(config.REQUEST_DELAY)

    return all_jobs


# ---------------------------------------------------------------------------
# 3. Generic HTML scraper template (BeautifulSoup)
# ---------------------------------------------------------------------------
def fetch_generic_html_jobs(list_url, card_selector, field_selectors, source_name="Generic"):
    """
    Generic template for scraping a static job-listing page with BeautifulSoup.

    Args:
        list_url: URL of the job listings page.
        card_selector: CSS selector matching each individual job 'card'.
        field_selectors: dict mapping schema field -> CSS selector
                          (relative to each card), e.g.:
                          {
                              "title": "h2.job-title",
                              "company": "span.company-name",
                              "location": "span.location",
                              "url": "a.job-link",        # uses href attribute
                              "description": "div.snippet",
                          }
        source_name: label stored in the 'source' column.

    NOTE: Many modern job boards (LinkedIn, Indeed, Naukri, etc.) render
    content via JavaScript and/or block scrapers per their Terms of Service.
    For those, prefer their official APIs or partner data feeds.
    This generic function is intended for static HTML pages that permit
    scraping (check robots.txt first).
    """
    jobs = []
    try:
        resp = requests.get(list_url, headers=config.REQUEST_HEADERS,
                             timeout=config.REQUEST_TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"[{source_name}] Error fetching {list_url}: {exc}")
        return jobs

    soup = BeautifulSoup(resp.text, "html.parser")
    cards = soup.select(card_selector)

    for card in cards:
        job = _empty_job(source=source_name, url=list_url)
        for field, selector in field_selectors.items():
            el = card.select_one(selector)
            if not el:
                continue
            if field == "url":
                job["url"] = el.get("href")
            else:
                job[field] = el.get_text(strip=True)
        jobs.append(job)

    return jobs


# ---------------------------------------------------------------------------
# Aggregator
# ---------------------------------------------------------------------------
def collect_all_jobs(use_remotive=True, use_adzuna=True, extra_jobs=None):
    """
    Collects jobs from all enabled sources and returns a single list.
    `extra_jobs` lets you append results from fetch_generic_html_jobs
    or any other custom source.
    """
    jobs = []
    if use_remotive:
        print("Fetching jobs from Remotive...")
        jobs.extend(fetch_remotive_jobs())
    if use_adzuna:
        print("Fetching jobs from Adzuna...")
        jobs.extend(fetch_adzuna_jobs())
    if extra_jobs:
        jobs.extend(extra_jobs)

    print(f"Collected {len(jobs)} job postings total.")
    return jobs


if __name__ == "__main__":
    jobs = collect_all_jobs(use_adzuna=False)
    for j in jobs[:3]:
        print(j["title"], "|", j["company"], "|", j["location"])

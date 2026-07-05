"""
ml/trend_analyzer.py

Machine-learning and statistical analysis over the processed jobs dataset:
  - Top in-demand skills (overall, by location, by job category)
  - Salary distribution / parsing of free-text salary fields
  - Job category clustering using TF-IDF + KMeans on job titles/descriptions
"""

import re
import sys
import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Skill demand
# ---------------------------------------------------------------------------
def top_skills(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """
    df must contain a 'skills' column where each row is a list of skill
    strings (already extracted by SkillExtractor).
    Returns a DataFrame with columns: skill, category, count
    """
    from nlp.skills_db import SKILL_TO_CATEGORY

    counter = {}
    for skills in df["skills"].dropna():
        for skill in skills:
            counter[skill] = counter.get(skill, 0) + 1

    rows = [
        {"skill": skill, "category": SKILL_TO_CATEGORY.get(skill, "Other"), "count": count}
        for skill, count in counter.items()
    ]
    result = pd.DataFrame(rows).sort_values("count", ascending=False)
    return result.head(top_n).reset_index(drop=True)


def skill_demand_by_group(df: pd.DataFrame, group_col: str = "location", top_n_skills: int = 10) -> pd.DataFrame:
    """
    Returns a long-format DataFrame: group_col, skill, count
    Useful for heatmaps / grouped bar charts of skill demand by location
    or by job category.
    """
    overall_top = set(top_skills(df, top_n=top_n_skills)["skill"])

    rows = []
    for group_value, group_df in df.groupby(group_col):
        counter = {}
        for skills in group_df["skills"].dropna():
            for skill in skills:
                if skill in overall_top:
                    counter[skill] = counter.get(skill, 0) + 1
        for skill, count in counter.items():
            rows.append({group_col: group_value, "skill": skill, "count": count})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Salary parsing & distribution
# ---------------------------------------------------------------------------
def parse_salary(salary_text):
    """
    Attempts to extract a numeric (min, max) salary range from messy
    free-text salary strings, e.g. "$80,000 - $100,000", "12 - 18 LPA",
    "$80k - $100k", "$120 - $170 /hour". Returns (min, max) as floats,
    or (None, None).
    """
    if not salary_text or not isinstance(salary_text, str):
        return None, None

    text = salary_text.lower()
    text = re.sub(r"(\d),(\d)k", r"\1.\2k", text)   # "31,2k" -> "31.2k"
    text = text.replace(",", "")
    matches = re.findall(r"\d+(?:\.\d+)?\s*k?", text)
    if not matches:
        return None, None

    numbers = []
    for m in matches:
        m = m.strip()
        if m.endswith("k"):
            numbers.append(float(m[:-1]) * 1_000)
        else:
            numbers.append(float(m))
    if not numbers:
        return None, None

    # Normalize LPA (lakhs per annum) to absolute INR figures
    if "lpa" in text or "lakh" in text:
        numbers = [n * 100000 for n in numbers]

    # Normalize hourly rates to an annual equivalent (~2080 working hrs/year)
    if "/hour" in text or "/hr" in text or "per hour" in text:
        numbers = [n * 2080 for n in numbers]

    if len(numbers) == 1:
        return numbers[0], numbers[0]
    return min(numbers), max(numbers)


def salary_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds salary_min / salary_max / salary_avg columns and returns the
    subset of rows where salary information was successfully parsed.
    """
    parsed = df["salary"].apply(parse_salary)
    out = df.copy()
    out["salary_min"] = parsed.apply(lambda t: t[0])
    out["salary_max"] = parsed.apply(lambda t: t[1])
    out["salary_avg"] = out[["salary_min", "salary_max"]].mean(axis=1)
    return out.dropna(subset=["salary_avg"])


# ---------------------------------------------------------------------------
# Job category clustering (unsupervised ML)
# ---------------------------------------------------------------------------
def cluster_job_categories(df: pd.DataFrame, n_clusters: int = 5, text_col: str = "title"):
    """
    Clusters job postings into n_clusters categories based on TF-IDF
    vectors of their titles (or descriptions). Returns the original
    DataFrame with an added 'cluster' column, plus the top terms per
    cluster for labeling.
    """
    texts = df[text_col].fillna("").astype(str)

    vectorizer = TfidfVectorizer(
        max_features=500, stop_words="english", ngram_range=(1, 2)
    )
    X = vectorizer.fit_transform(texts)

    n_clusters = min(n_clusters, max(1, X.shape[0]))
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(X)

    out = df.copy()
    out["cluster"] = labels

    # Top terms per cluster (cluster center weights)
    terms = np.array(vectorizer.get_feature_names_out())
    top_terms_per_cluster = {}
    for i, center in enumerate(model.cluster_centers_):
        top_indices = center.argsort()[-6:][::-1]
        top_terms_per_cluster[i] = ", ".join(terms[top_indices])

    return out, top_terms_per_cluster


if __name__ == "__main__":
    # Quick smoke test with dummy data
    sample = pd.DataFrame({
        "title": ["Data Scientist", "Python Developer", "Data Analyst", "ML Engineer"],
        "location": ["Remote", "Hyderabad", "Bangalore", "Remote"],
        "salary": ["$90,000 - $120,000", None, "8 - 12 LPA", "$100000"],
        "skills": [
            ["python", "machine learning", "sql"],
            ["python", "django", "git"],
            ["sql", "excel", "tableau"],
            ["python", "tensorflow", "machine learning"],
        ],
    })
    print(top_skills(sample))
    print(salary_distribution(sample)[["title", "salary_avg"]])

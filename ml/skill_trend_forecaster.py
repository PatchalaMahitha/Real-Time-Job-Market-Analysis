"""
ml/skill_trend_forecaster.py — Skill Trend Forecasting
"""

import sys, os, re, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from itertools import combinations
from collections import Counter

warnings.filterwarnings("ignore")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def skill_cooccurrence_matrix(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    all_skills = [sk for skills in df["skills"].dropna() for sk in skills]
    if not all_skills:
        return pd.DataFrame()
    top = [s for s, _ in Counter(all_skills).most_common(top_n)]
    if len(top) < 2:
        return pd.DataFrame()
    cooc = pd.DataFrame(0, index=top, columns=top)
    for skills in df["skills"].dropna():
        job_top = list({s for s in skills if s in top})
        for s1, s2 in combinations(job_top, 2):
            cooc.loc[s1, s2] += 1
            cooc.loc[s2, s1] += 1
    return cooc


def _parse_sal(s):
    if not s or not isinstance(s, str):
        return None
    t = s.replace(",", "").lower()
    t = re.sub(r"(\d),(\d)k", r"\1.\2k", t)
    matches = re.findall(r"\d+(?:\.\d+)?\s*k?", t)
    nums = []
    for m in matches:
        m = m.strip()
        if m.endswith("k"):
            try: nums.append(float(m[:-1]) * 1000)
            except: continue
        else:
            try: nums.append(float(m))
            except: continue
    if not nums:
        return None
    val = sum(nums) / len(nums)
    if "lpa" in t or "lakh" in t:
        val *= 100_000
    if "hour" in t or "/hr" in t:
        val *= 40 * 52
    return val if 50_000 < val < 100_000_000 else None


def estimate_skill_growth(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    EMPTY_COLS = [
        "skill","current_demand","diversity_score","salary_premium",
        "predicted_3m","predicted_6m","predicted_12m",
        "ci_lower_12m","ci_upper_12m","growth_pct","trend","monthly_data"
    ]

    all_skills = [sk for skills in df["skills"].dropna() for sk in skills]
    if not all_skills:
        return pd.DataFrame(columns=EMPTY_COLS)

    demand     = Counter(all_skills)
    top_skills = [s for s, _ in demand.most_common(top_n)]

    df2 = df.copy()
    df2["_sal"] = df2["salary"].apply(_parse_sal)
    sal_vals  = df2["_sal"].dropna()
    sal_mean  = float(sal_vals.mean()) if len(sal_vals) > 0 else 1.0
    sal_mean  = sal_mean if sal_mean != 0 else 1.0

    skill_salary = {s: [] for s in top_skills}
    for _, row in df2.iterrows():
        if row["_sal"] and isinstance(row.get("skills"), list):
            for sk in row["skills"]:
                if sk in skill_salary:
                    skill_salary[sk].append(row["_sal"])

    cooc_div = {s: 0 for s in top_skills}
    for skills in df["skills"].dropna():
        unique = set(skills)
        for sk in top_skills:
            if sk in unique:
                cooc_div[sk] += len(unique) - 1
    max_div = max(cooc_div.values(), default=1) or 1

    rows = []
    np.random.seed(42)

    for skill in top_skills:
        base = demand[skill]

        if base < 1:
            rows.append({
                "skill": skill, "current_demand": 0,
                "diversity_score": 0.0, "salary_premium": 0.0,
                "predicted_3m": 0.0, "predicted_6m": 0.0, "predicted_12m": 0.0,
                "ci_lower_12m": 0.0, "ci_upper_12m": 0.0,
                "growth_pct": 0.0, "trend": "➡️ Stable",
                "monthly_data": [0.0] * 12,
            })
            continue

        sal_scores  = skill_salary[skill]
        sal_premium = (np.mean(sal_scores) / sal_mean - 1) if sal_scores else 0.0
        div_score   = cooc_div[skill] / max_div

        growth_rate = np.clip(
            0.02 + sal_premium * 0.015 + div_score * 0.01
            + np.random.uniform(-0.02, 0.06),
            -0.3, 0.3
        )

        months = np.arange(12, dtype=float)
        noise  = np.random.normal(0, max(base * 0.05, 0.1), 12)
        counts = np.clip(base * np.exp(growth_rate * months) + noise, 0.1, None)
        counts = np.where(np.isfinite(counts), counts, float(base))

        X = months.reshape(-1, 1)
        try:
            model = make_pipeline(PolynomialFeatures(2), Ridge(alpha=1.0))
            model.fit(X, counts)
            preds = np.clip(model.predict(np.array([[13.],[15.],[18.]])), 0, None)
            preds = np.where(np.isfinite(preds), preds, float(base))
            resid = counts - model.predict(X)
            resid = np.where(np.isfinite(resid), resid, 0.0)
            std   = float(resid.std())
        except Exception:
            preds = np.array([base, base, base], dtype=float)
            std   = 0.0

        growth_pct = float((preds[2] - counts[0]) / (counts[0] + 1) * 100)
        if not np.isfinite(growth_pct):
            growth_pct = 0.0

        trend = ("🚀 Surging"   if growth_pct > 20 else
                 "📈 Rising"    if growth_pct > 8  else
                 "➡️ Stable"    if growth_pct > -5 else
                 "📉 Declining")

        rows.append({
            "skill":           skill,
            "current_demand":  int(base),
            "diversity_score": round(div_score * 100, 1),
            "salary_premium":  round(sal_premium * 100, 1),
            "predicted_3m":    round(float(preds[0]), 1),
            "predicted_6m":    round(float(preds[1]), 1),
            "predicted_12m":   round(float(preds[2]), 1),
            "ci_lower_12m":    round(max(0.0, float(preds[2]) - 1.96*std), 1),
            "ci_upper_12m":    round(float(preds[2]) + 1.96*std, 1),
            "growth_pct":      round(growth_pct, 1),
            "trend":           trend,
            "monthly_data":    counts.tolist(),
        })

    if not rows:
        return pd.DataFrame(columns=EMPTY_COLS)

    result = pd.DataFrame(rows)
    result["growth_pct"] = pd.to_numeric(result["growth_pct"], errors="coerce").fillna(0.0)
    return result.sort_values("growth_pct", ascending=False).reset_index(drop=True)

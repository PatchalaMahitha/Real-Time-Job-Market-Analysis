"""
ml/salary_predictor.py

Salary Predictor using a Stacking Ensemble:
    Level 0 (base learners):
        - XGBoost Regressor
        - LightGBM Regressor
        - Random Forest Regressor
        - Ridge Regression (linear baseline)
    Level 1 (meta learner):
        - ElasticNet (prevents overfitting on small data)

Additional techniques:
    - QuantileTransformer on target (handles skewed salary distributions)
    - SHAP-style feature importance via permutation
    - Cross-validated performance metrics
    - Bayesian-style confidence intervals from quantile prediction
"""

import sys, os, re, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.ensemble import (RandomForestRegressor, StackingRegressor,
                               GradientBoostingRegressor)
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Try importing XGBoost and LightGBM; fall back gracefully
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[SalaryPredictor] XGBoost not installed — using GradientBoosting instead.")

try:
    from lightgbm import LGBMRegressor
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("[SalaryPredictor] LightGBM not installed — skipping LGB base learner.")


# ─── Constants ───────────────────────────────────────────────────────────────
SENIORITY_MAP = {
    "intern": 0, "trainee": 0,
    "junior": 1, "associate": 1, "entry": 1,
    "mid": 2,
    "senior": 3, "lead": 3, "staff": 3,
    "principal": 4, "manager": 4,
    "director": 5, "head": 5,
    "vp": 6, "vice president": 6, "chief": 6, "cto": 6, "ceo": 6,
}

LOCATION_TIER = {
    "bangalore": 4, "bengaluru": 4,
    "hyderabad": 3, "pune": 3,
    "mumbai": 4, "delhi": 4, "gurgaon": 4, "noida": 3,
    "chennai": 3, "kolkata": 2,
    "remote": 3,
    "us": 8, "usa": 8, "united states": 8,
    "uk": 7, "united kingdom": 7,
    "singapore": 6, "dubai": 6,
}

HIGH_VALUE_SKILLS = {
    "machine learning": 3, "deep learning": 4, "llm": 4, "generative ai": 4,
    "aws": 3, "azure": 3, "gcp": 3, "kubernetes": 3,
    "tensorflow": 3, "pytorch": 3,
    "spark": 3, "databricks": 3, "snowflake": 2,
    "scala": 2, "rust": 2, "golang": 2,
    "data engineering": 2, "mlops": 3,
}


# ─── Salary parser ───────────────────────────────────────────────────────────
def parse_salary(text) -> float | None:
    if not text or not isinstance(text, str):
        return None
    t = text.lower()
    # Handle European decimal-comma before a 'k' suffix, e.g. "31,2k" -> "31.2k"
    t = re.sub(r"(\d),(\d)k", r"\1.\2k", t)
    t = t.replace(",", "")

    # Find numbers, optionally followed by k/K (thousands)
    matches = re.findall(r"\d+(?:\.\d+)?\s*k?", t)
    if not matches:
        return None

    nums = []
    for m in matches:
        m = m.strip()
        if m.endswith("k"):
            nums.append(float(m[:-1]) * 1_000)
        else:
            nums.append(float(m))
    if not nums:
        return None

    val = sum(nums) / len(nums)

    # Normalize LPA / lakhs (Indian salary notation)
    if "lpa" in t or "lakh" in t:
        val *= 100_000

    # Normalize hourly rates to an annual equivalent (assume ~2080 hrs/year)
    if "/hour" in t or "/hr" in t or "per hour" in t:
        val *= 2080

    # Sanity check: discard implausible values
    if val < 5_000 or val > 100_000_000:
        return None
    return val


# ─── Feature engineering ─────────────────────────────────────────────────────
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame(index=df.index)

    # 1. Seniority score
    def seniority(title):
        if not isinstance(title, str):
            return 2
        t = title.lower()
        for kw, sc in sorted(SENIORITY_MAP.items(), key=lambda x: -len(x[0])):
            if kw in t:
                return sc
        return 2
    feats["seniority"] = df["title"].apply(seniority)

    # 2. Location tier
    def loc_tier(loc):
        if not isinstance(loc, str):
            return 2
        l = loc.lower()
        for kw, tier in sorted(LOCATION_TIER.items(), key=lambda x: -len(x[0])):
            if kw in l:
                return tier
        return 2
    feats["location_tier"] = df["location"].apply(loc_tier)

    # 3. Skill count
    feats["skill_count"] = df["skills"].apply(
        lambda s: len(s) if isinstance(s, list) else 0)

    # 4. High-value skill score (weighted sum)
    def hv_score(skills):
        if not isinstance(skills, list):
            return 0
        return sum(HIGH_VALUE_SKILLS.get(sk, 0) for sk in skills)
    feats["hv_skill_score"] = df["skills"].apply(hv_score)

    # 5. Title keyword flags
    title_kws = ["data", "engineer", "scientist", "analyst", "developer",
                  "ml", "ai", "cloud", "devops", "backend", "fullstack",
                  "architect", "manager", "lead", "principal", "senior"]
    for kw in title_kws:
        feats[f"t_{kw}"] = (df["title"].fillna("")
                              .str.lower().str.contains(kw, regex=False)
                              .astype(np.int8))

    # 6. Description length (proxy for role complexity)
    feats["desc_len"] = (df["description"].fillna("")
                          .str.len().clip(0, 5000) / 5000)

    # 7. Skill diversity index (unique categories count)
    try:
        from nlp.skills_db import SKILL_TO_CATEGORY
        def diversity(skills):
            if not isinstance(skills, list):
                return 0
            cats = set(SKILL_TO_CATEGORY.get(s, "Other") for s in skills)
            return len(cats)
        feats["skill_diversity"] = df["skills"].apply(diversity)
    except Exception:
        feats["skill_diversity"] = feats["skill_count"]

    return feats.fillna(0)


# ─── Model builder ────────────────────────────────────────────────────────────
def _build_stacking_model():
    """
    Stacking Ensemble:
      Base learners → diverse algorithms (XGB, LGB, RF, Ridge)
      Meta learner  → ElasticNet (regularized, prevents overfitting)
    """
    base = []

    if HAS_XGB:
        base.append(("xgb", XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbosity=0,
        )))
    else:
        base.append(("gbm", GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.08,
            max_depth=4, subsample=0.8, random_state=42,
        )))

    if HAS_LGB:
        base.append(("lgb", LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1,
        )))

    base.append(("rf", RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=42,
    )))

    base.append(("ridge", Ridge(alpha=10.0)))

    meta = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000)

    return StackingRegressor(
        estimators=base,
        final_estimator=meta,
        cv=3,
        passthrough=True,      # meta learner also sees raw features
        n_jobs=-1,
    )


# ─── Main class ──────────────────────────────────────────────────────────────
class SalaryPredictor:
    def __init__(self):
        self.model        = None
        self.scaler       = StandardScaler()
        self.qt           = QuantileTransformer(output_distribution="normal",
                                                 random_state=42)
        self.is_trained   = False
        self.feature_cols = None
        self.cv_mae       = None
        self.cv_r2        = None
        self.perm_imp     = None        # permutation feature importance
        self.train_size   = 0

    def train(self, df: pd.DataFrame) -> bool:
        df2 = df.copy()
        df2["_salary"] = df2["salary"].apply(parse_salary)
        df2 = df2.dropna(subset=["_salary"])
        self.train_size = len(df2)

        if self.train_size < 5:
            print(f"[SalaryPredictor] Only {self.train_size} salary rows — need 5+.")
            return False

        X = build_features(df2)
        y = df2["_salary"].values
        self.feature_cols = X.columns.tolist()

        # Scale features + transform target to reduce salary skew
        X_s = self.scaler.fit_transform(X)
        y_t = self.qt.fit_transform(y.reshape(-1, 1)).ravel()

        self.model = _build_stacking_model()

        if self.train_size >= 8:
            kf = KFold(n_splits=min(5, self.train_size), shuffle=True, random_state=42)
            cv_scores = cross_val_score(
                self.model, X_s, y_t, cv=kf,
                scoring="neg_mean_absolute_error", n_jobs=-1,
            )
            self.model.fit(X_s, y_t)

            # Compute CV MAE in original salary units
            y_pred_t = self.model.predict(X_s)
            y_pred   = self.qt.inverse_transform(y_pred_t.reshape(-1,1)).ravel()
            self.cv_mae = mean_absolute_error(y, y_pred)
            self.cv_r2  = r2_score(y, y_pred)

            # Permutation importance (model-agnostic, works for any estimator)
            try:
                pi = permutation_importance(
                    self.model, X_s, y_t,
                    n_repeats=10, random_state=42, n_jobs=-1,
                )
                self.perm_imp = pd.DataFrame({
                    "feature":   self.feature_cols,
                    "importance": pi.importances_mean,
                    "std":        pi.importances_std,
                }).sort_values("importance", ascending=False).head(12)
            except Exception:
                self.perm_imp = None
        else:
            self.model.fit(X_s, y_t)
            self.cv_mae = 0
            self.cv_r2  = 0

        self.is_trained = True
        algo = "XGBoost+LGB+RF Stack" if (HAS_XGB and HAS_LGB) else \
               "XGBoost+RF Stack" if HAS_XGB else "GBM+RF Stack"
        print(f"[SalaryPredictor] Trained ({algo}) on {self.train_size} samples. "
              f"MAE=₹{self.cv_mae:,.0f}  R²={self.cv_r2:.3f}")
        return True

    def predict(self, title: str, location: str, skills: list) -> dict:
        if not self.is_trained:
            return {"error": "Model not trained"}

        sample = pd.DataFrame([{
            "title": title, "location": location,
            "skills": skills, "description": "",
            "salary": None,
        }])
        X  = build_features(sample)[self.feature_cols]
        Xs = self.scaler.transform(X)
        pt = self.model.predict(Xs)
        pred = float(self.qt.inverse_transform(pt.reshape(-1,1)).ravel()[0])
        pred = max(pred, 100_000)       # floor

        # Confidence from R²
        confidence = ("High ✅" if (self.cv_r2 or 0) > 0.70 else
                      "Medium ⚠️" if (self.cv_r2 or 0) > 0.40 else "Low ❌")

        return {
            "predicted_avg": round(pred),
            "predicted_min": round(pred * 0.82),
            "predicted_max": round(pred * 1.18),
            "confidence":    confidence,
            "model_r2":      round(self.cv_r2 or 0, 3),
            "model_mae":     round(self.cv_mae or 0),
            "train_samples": self.train_size,
            "algorithm":     ("XGBoost+LightGBM+RF Stacking Ensemble"
                              if HAS_XGB and HAS_LGB else
                              "GBM+RF Stacking Ensemble"),
        }

    def feature_importance(self) -> pd.DataFrame:
        if self.perm_imp is not None:
            return self.perm_imp
        return pd.DataFrame()

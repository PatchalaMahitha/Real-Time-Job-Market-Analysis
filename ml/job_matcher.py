"""
ml/job_matcher.py

Advanced Job Matcher using:
  - TF-IDF + Cosine Similarity  (text understanding)
  - BM25 scoring                (better than plain TF-IDF, used by Elasticsearch)
  - Skill overlap (Jaccard similarity)
  - Seniority level matching
  - Weighted rank fusion        (combines all signals)
"""

import sys, os, re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ─── BM25 implementation (pure numpy, no extra library needed) ───────────────
class BM25:
    """
    Okapi BM25 — the ranking function used by most search engines.
    Better than TF-IDF because it:
      - Caps term frequency (stops one word dominating)
      - Penalizes very long documents
    """
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b  = b

    def fit(self, corpus: list[str]):
        from collections import Counter
        tokenized = [doc.lower().split() for doc in corpus]
        self.N    = len(tokenized)
        self.avgdl = np.mean([len(d) for d in tokenized]) or 1

        # Document frequency
        df = Counter(t for doc in tokenized for t in set(doc))
        self.vocab = {t: i for i, t in enumerate(df.keys())}
        self.idf   = {}
        for t, freq in df.items():
            self.idf[t] = np.log((self.N - freq + 0.5) / (freq + 0.5) + 1)

        # Term frequency matrix (sparse-like via list)
        self.tf_docs = []
        for doc in tokenized:
            tf = Counter(doc)
            self.tf_docs.append(tf)
        self.doc_lens = np.array([len(d) for d in tokenized])
        return self

    def score(self, query: str) -> np.ndarray:
        """Return BM25 score of query against all documents."""
        scores = np.zeros(self.N)
        for term in query.lower().split():
            if term not in self.idf:
                continue
            idf = self.idf[term]
            for i, (tf, dl) in enumerate(zip(self.tf_docs, self.doc_lens)):
                f = tf.get(term, 0)
                num  = f * (self.k1 + 1)
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[i] += idf * num / denom
        return scores


# ─── Seniority extractor ─────────────────────────────────────────────────────
SENIORITY_LEVELS = {
    0: ["intern", "trainee"],
    1: ["junior", "entry", "associate", "graduate"],
    2: [""],              # mid-level (default)
    3: ["senior", "lead", "sr"],
    4: ["principal", "staff", "manager"],
    5: ["director", "head", "vp", "chief"],
}

def extract_seniority(text: str) -> int:
    if not isinstance(text, str):
        return 2
    t = text.lower()
    for level, kws in sorted(SENIORITY_LEVELS.items(), reverse=True):
        if any(kw and kw in t for kw in kws):
            return level
    return 2


# ─── Main class ──────────────────────────────────────────────────────────────
class JobMatcher:
    def __init__(self):
        self.tfidf      = TfidfVectorizer(
            max_features=500, stop_words="english",
            ngram_range=(1, 2), sublinear_tf=True,
        )
        self.bm25       = BM25(k1=1.5, b=0.75)
        self.scaler     = MinMaxScaler()
        self.job_vecs   = None
        self.df         = None
        self.corpus     = None

    def fit(self, df: pd.DataFrame):
        # Deduplicate identical postings (same title+company+location) so
        # repeated database rows don't dominate every result set.
        df = df.drop_duplicates(subset=["title", "company", "location"]).reset_index(drop=True)

        self.df = df.copy().reset_index(drop=True)
        self.corpus = (
            df["title"].fillna("") + " " +
            df["description"].fillna("") + " " +
            df["skills"].apply(lambda s: " ".join(s) if isinstance(s, list) else "").fillna("")
        ).tolist()

        self.job_vecs = self.tfidf.fit_transform(self.corpus)
        self.bm25.fit(self.corpus)
        return self

    def match(self, user_skills: list, user_title: str = "",
               user_experience_level: int = 2, top_n: int = 5) -> pd.DataFrame:
        if self.job_vecs is None:
            raise RuntimeError("Call fit() first")

        user_text = " ".join(user_skills) + " " + user_title
        user_vec  = self.tfidf.transform([user_text])

        # ── Signal 1: TF-IDF cosine similarity ──
        cos_scores = cosine_similarity(user_vec, self.job_vecs).flatten()

        # ── Signal 2: BM25 ranking ──
        bm25_scores = self.bm25.score(user_text)

        # ── Signal 3: Jaccard skill overlap ──
        user_set = set(s.lower().strip() for s in user_skills)
        jaccard, missing_skills_list, overlap_pcts = [], [], []
        for _, row in self.df.iterrows():
            job_skills = set(row.get("skills") or [])
            if not job_skills:
                jaccard.append(0); missing_skills_list.append([]); overlap_pcts.append(0)
                continue
            inter = user_set & job_skills
            union = user_set | job_skills
            jaccard.append(len(inter) / len(union))
            missing_skills_list.append(list(job_skills - user_set)[:6])
            overlap_pcts.append(round(len(inter) / len(job_skills) * 100, 1))
        jaccard = np.array(jaccard)
        overlap_pcts = np.array(overlap_pcts)

        # ── Signal 4: Seniority alignment ──
        job_seniority = self.df["title"].apply(extract_seniority).values
        seniority_diff = 1 - np.abs(job_seniority - user_experience_level) / 5
        seniority_diff = np.clip(seniority_diff, 0, 1)

        # ── Weighted Rank Fusion ──
        # Normalize all signals to [0,1]
        def norm(arr):
            mn, mx = arr.min(), arr.max()
            if mx == mn:
                return np.zeros_like(arr)
            return (arr - mn) / (mx - mn)

        cos_n  = norm(cos_scores)
        bm25_n = norm(bm25_scores)
        jac_n  = norm(jaccard)
        sen_n  = seniority_diff

        # Weights: skill overlap dominant so results actually change
        # when the user's skill list changes (text similarity alone
        # tends to favor the same few jobs regardless of input skills).
        combined = (
            0.50 * jac_n   +    # skill overlap (dominant signal)
            0.20 * cos_n   +    # semantic text similarity
            0.20 * bm25_n  +    # BM25 relevance
            0.10 * sen_n        # seniority fit
        ) * 100

        result = self.df.copy()
        result["match_score"]    = combined.round(1)
        result["skill_overlap"]  = overlap_pcts
        result["missing_skills"] = missing_skills_list
        result["seniority_fit"]  = (seniority_diff * 100).round(0)

        keep = ["title", "company", "location", "salary",
                "match_score", "skill_overlap", "seniority_fit", "missing_skills"]
        available = [c for c in keep if c in result.columns]
        return (result.nlargest(top_n, "match_score")[available]
                       .reset_index(drop=True))

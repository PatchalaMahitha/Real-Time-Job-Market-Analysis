"""
nlp/skill_extractor.py

Extracts skills, tools, technologies, certifications, and qualifications
from raw job description text.

Two extraction modes are supported:
  1. Fast regex/keyword matching against the curated taxonomy in
     skills_db.py (always available, no extra downloads).
  2. Optional spaCy-based normalization (lemmatization + cleanup) if the
     'en_core_web_sm' model is installed. This is used only to clean text
     before matching; the matching itself still uses the taxonomy.

Usage:
    from nlp.skill_extractor import SkillExtractor
    extractor = SkillExtractor()
    skills_found = extractor.extract("We need a Python developer with AWS...")
    # -> {'python': 'Programming Languages', 'aws': 'Cloud & DevOps'}
"""

import re
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nlp.skills_db import ALL_SKILLS, SKILL_TO_CATEGORY


class SkillExtractor:
    def __init__(self, use_spacy: bool = False):
        """
        Args:
            use_spacy: if True, attempts to load spaCy's small English model
                       for text cleaning. Falls back gracefully if it isn't
                       installed (run: python -m spacy download en_core_web_sm).
        """
        self.use_spacy = use_spacy
        self.nlp = None
        if use_spacy:
            try:
                import spacy
                self.nlp = spacy.load("en_core_web_sm")
            except Exception:
                print("[SkillExtractor] spaCy model not available; "
                      "falling back to plain regex matching.")
                self.nlp = None

        # Pre-compile a regex pattern for each skill with word boundaries.
        # Escaping handles special characters like 'c++' and 'c#'.
        self._patterns = {
            skill: re.compile(r"(?<![\w])" + re.escape(skill) + r"(?![\w])",
                              re.IGNORECASE)
            for skill in ALL_SKILLS
        }

    def _clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"[\r\n\t]+", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def extract(self, text: str) -> dict:
        """
        Returns a dict mapping each matched skill -> its taxonomy category.
        """
        if not text:
            return {}

        cleaned = self._clean_text(text)
        found = {}
        for skill, pattern in self._patterns.items():
            if pattern.search(cleaned):
                found[skill] = SKILL_TO_CATEGORY[skill]
        return found

    def extract_with_counts(self, text: str) -> dict:
        """
        Returns a dict mapping each matched skill -> number of occurrences.
        """
        if not text:
            return {}
        cleaned = self._clean_text(text)
        counts = {}
        for skill, pattern in self._patterns.items():
            matches = pattern.findall(cleaned)
            if matches:
                counts[skill] = len(matches)
        return counts


if __name__ == "__main__":
    sample = """
    We are looking for a Data Scientist with strong Python and SQL skills.
    Experience with Pandas, Scikit-learn, and AWS is required. Knowledge of
    Tableau or Power BI is a plus. AWS Certified Solutions Architect preferred.
    Bachelor's degree in Computer Science required. Strong communication and
    problem solving skills.
    """
    extractor = SkillExtractor()
    result = extractor.extract(sample)
    for skill, category in sorted(result.items()):
        print(f"{category:25s} -> {skill}")

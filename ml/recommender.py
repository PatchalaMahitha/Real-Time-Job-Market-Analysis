"""
ml/recommender.py

Recommends learning resources (courses/certifications) to help users close
skill gaps identified between their current skill set and the most
in-demand skills found in the live job market data.
"""

import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.trend_analyzer import top_skills


# A small curated mapping of skill -> recommended courses.
# In production, this could be replaced/augmented with a live API
# (e.g. Coursera, Udemy, edX catalogs).
COURSE_CATALOG = {
    "python": [("Python for Everybody (Coursera)", "https://www.coursera.org/specializations/python")],
    "sql": [("SQL for Data Science (Coursera)", "https://www.coursera.org/learn/sql-for-data-science")],
    "machine learning": [("Machine Learning Specialization (Coursera, Andrew Ng)", "https://www.coursera.org/specializations/machine-learning-introduction")],
    "deep learning": [("Deep Learning Specialization (Coursera)", "https://www.coursera.org/specializations/deep-learning")],
    "tensorflow": [("TensorFlow Developer Certificate Prep (Coursera)", "https://www.coursera.org/professional-certificates/tensorflow-in-practice")],
    "pytorch": [("PyTorch for Deep Learning (Udemy)", "https://www.udemy.com/course/pytorch-for-deep-learning/")],
    "tableau": [("Data Visualization with Tableau (Coursera)", "https://www.coursera.org/specializations/data-visualization")],
    "power bi": [("Microsoft Power BI Data Analyst (Coursera)", "https://www.coursera.org/professional-certificates/microsoft-power-bi-data-analyst")],
    "aws": [("AWS Certified Cloud Practitioner (AWS Training)", "https://aws.amazon.com/certification/certified-cloud-practitioner/")],
    "azure": [("Microsoft Azure Fundamentals AZ-900", "https://learn.microsoft.com/en-us/certifications/azure-fundamentals/")],
    "docker": [("Docker for Beginners (Udemy)", "https://www.udemy.com/course/docker-mastery/")],
    "kubernetes": [("Kubernetes for the Absolute Beginners (Udemy)", "https://www.udemy.com/course/learn-kubernetes/")],
    "pandas": [("Data Analysis with Python (freeCodeCamp)", "https://www.freecodecamp.org/learn/data-analysis-with-python/")],
    "scikit-learn": [("Applied Machine Learning in Python (Coursera)", "https://www.coursera.org/learn/python-machine-learning")],
    "nlp": [("NLP Specialization (Coursera, DeepLearning.AI)", "https://www.coursera.org/specializations/natural-language-processing")],
    "natural language processing": [("NLP Specialization (Coursera, DeepLearning.AI)", "https://www.coursera.org/specializations/natural-language-processing")],
    "spark": [("Big Data Analysis with Apache Spark (edX)", "https://www.edx.org/learn/apache-spark")],
    "git": [("Git & GitHub Crash Course (freeCodeCamp)", "https://www.freecodecamp.org/news/git-and-github-crash-course/")],
    "excel": [("Excel Skills for Business (Coursera)", "https://www.coursera.org/specializations/excel")],
    "django": [("Django for Everybody (Coursera)", "https://www.coursera.org/specializations/django")],
    "react": [("React - The Complete Guide (Udemy)", "https://www.udemy.com/course/react-the-complete-guide-incl-redux/")],
}

GENERIC_RESOURCE = ("Search this skill on Coursera / Udemy / freeCodeCamp", "https://www.coursera.org/search")


def recommend_courses(df: pd.DataFrame, user_skills: list[str], top_n_market_skills: int = 20, max_recommendations: int = 8):
    """
    Compares the user's current skills against the top in-demand skills
    found in the job market dataset and returns course recommendations
    for the gap skills, ordered by market demand.

    Args:
        df: processed jobs DataFrame (must have a 'skills' column).
        user_skills: list of skill names the user already has
                      (case-insensitive, e.g. ["python", "excel"]).
        top_n_market_skills: how many top market skills to consider.
        max_recommendations: cap on number of skill gaps returned.

    Returns:
        A DataFrame with columns: skill, category, demand_count,
        recommended_course, course_url
    """
    user_skills_lower = {s.strip().lower() for s in user_skills}
    market_top = top_skills(df, top_n=top_n_market_skills)

    gap = market_top[~market_top["skill"].isin(user_skills_lower)]
    gap = gap.head(max_recommendations).copy()

    courses, urls = [], []
    for skill in gap["skill"]:
        resource = COURSE_CATALOG.get(skill, [GENERIC_RESOURCE])[0]
        courses.append(resource[0])
        urls.append(resource[1])

    gap["recommended_course"] = courses
    gap["course_url"] = urls
    gap = gap.rename(columns={"count": "demand_count"})
    return gap.reset_index(drop=True)


if __name__ == "__main__":
    sample = pd.DataFrame({
        "skills": [
            ["python", "sql", "machine learning"],
            ["python", "tableau", "excel"],
            ["sql", "power bi", "excel"],
            ["python", "aws", "docker"],
        ]
    })
    print(recommend_courses(sample, user_skills=["python", "excel"]))

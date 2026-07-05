"""
nlp/skills_db.py

A curated taxonomy of skills, tools, technologies, and certifications used
to scan job descriptions. Extend these lists over time to improve coverage.

Each entry is stored in lowercase. Multi-word skills are matched as phrases.
"""

PROGRAMMING_LANGUAGES = [
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang",
    "rust", "r", "scala", "kotlin", "swift", "php", "ruby", "sql", "matlab",
    "bash", "shell scripting", "perl",
]

DATA_ML_TOOLS = [
    "pandas", "numpy", "scikit-learn", "sklearn", "tensorflow", "pytorch",
    "keras", "xgboost", "lightgbm", "nlp", "natural language processing",
    "computer vision", "deep learning", "machine learning", "opencv",
    "spacy", "nltk", "huggingface", "transformers", "llm", "generative ai",
    "mlops", "feature engineering", "statistics", "data modeling",
    "predictive modeling", "time series analysis",
]

DATA_ENGINEERING = [
    "etl", "airflow", "spark", "pyspark", "hadoop", "kafka", "snowflake",
    "databricks", "dbt", "redshift", "bigquery", "data warehousing",
    "data pipelines", "data lake",
]

DATABASES = [
    "mysql", "postgresql", "postgres", "mongodb", "sqlite", "oracle",
    "cassandra", "dynamodb", "elasticsearch", "redis", "nosql", "firebase",
]

WEB_FRAMEWORKS = [
    "django", "flask", "fastapi", "react", "react.js", "angular", "vue",
    "vue.js", "node.js", "express.js", "spring boot", "next.js",
    "streamlit", "dash",
]

CLOUD_DEVOPS = [
    "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "ci/cd",
    "jenkins", "terraform", "ansible", "linux", "git", "github", "gitlab",
    "devops", "cloud computing", "microservices", "serverless",
]

VISUALIZATION_BI = [
    "tableau", "power bi", "looker", "matplotlib", "seaborn", "plotly",
    "data visualization", "excel", "google sheets", "qlik",
]

WEB_SCRAPING = [
    "beautifulsoup", "selenium", "scrapy", "web scraping", "requests",
]

CERTIFICATIONS = [
    "aws certified", "azure certified", "pmp", "scrum master", "csm",
    "google data analytics certificate", "comptia", "ccna", "cissp",
    "six sigma", "itil", "tableau certified", "databricks certified",
    "tensorflow developer certificate", "deep learning specialization",
]

SOFT_SKILLS = [
    "communication", "teamwork", "problem solving", "leadership",
    "stakeholder management", "project management", "agile", "scrum",
    "critical thinking", "time management", "collaboration",
    "presentation skills", "analytical skills",
]

QUALIFICATIONS = [
    "bachelor's degree", "master's degree", "phd", "b.tech", "m.tech",
    "bca", "mca", "mba", "b.sc", "m.sc",
]

# Combine into one master dictionary: category -> list of skills
SKILL_TAXONOMY = {
    "Programming Languages": PROGRAMMING_LANGUAGES,
    "Data & ML": DATA_ML_TOOLS,
    "Data Engineering": DATA_ENGINEERING,
    "Databases": DATABASES,
    "Web Frameworks": WEB_FRAMEWORKS,
    "Cloud & DevOps": CLOUD_DEVOPS,
    "Visualization & BI": VISUALIZATION_BI,
    "Web Scraping": WEB_SCRAPING,
    "Certifications": CERTIFICATIONS,
    "Soft Skills": SOFT_SKILLS,
    "Qualifications": QUALIFICATIONS,
}

# Flat lookup: skill -> category, sorted longest-first so phrase matching
# prefers multi-word skills (e.g. "machine learning" before "machine").
ALL_SKILLS = []
SKILL_TO_CATEGORY = {}
for category, skills in SKILL_TAXONOMY.items():
    for skill in skills:
        ALL_SKILLS.append(skill)
        SKILL_TO_CATEGORY[skill] = category

ALL_SKILLS = sorted(set(ALL_SKILLS), key=len, reverse=True)

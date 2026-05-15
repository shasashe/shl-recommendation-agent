
"""
ranker.py  —  TF-IDF + keyword-boost ranking.

Key fixes vs original:
1. KEYWORD_MAP is now role-aware, not just 3 buckets.
   frontend, support_role, sql_data, personality each get
   their own signal words that map to catalog terms.
2. Boost is applied per-category independently so a query
   that matches "frontend" gets frontend signals boosted
   even if it also contains generic coding words.
3. build_documents() now concatenates languages + duration
   so language-specific queries surface the right items.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Maps query signals → catalog text terms to boost
ROLE_KEYWORD_MAP = {
    "leadership": {
        "query_signals": [
            "leadership", "manager", "management",
            "executive", "director", "cxo", "vp",
            "senior leader", "head of", "engineering manager",
            "people manager"
        ],
        "catalog_boost_terms": [
            "leadership", "personality", "behavior",
            "manager", "opq", "strategic", "influence",
            "enterprise leadership", "benchmark", "leader",
            "complex", "business results", "impact"
        ],
    },
    "coding_backend": {
        "query_signals": [
            "java", "python", "backend", "software engineer",
            "developer", "spring", "microservice", "api",
            "kafka", "docker", "aws", "cloud", "devops",
            "rust", "go ", "golang", "scala", "node",
            "ci/cd", "kubernetes", "k8s"
        ],
        "catalog_boost_terms": [
            "java", "python", "coding", "software",
            "developer", "backend", "spring", "kafka",
            "docker", "aws", "linux", "agile", "git",
            "knowledge", "skills", "programming"
        ],
    },
    "frontend": {
        "query_signals": [
            "frontend", "front end", "front-end",
            "angular", "react", "vue", "javascript",
            "css", "html", "ui developer", "web developer",
            "typescript", "jquery", "ui engineer"
        ],
        "catalog_boost_terms": [
            "angular", "react", "javascript", "css",
            "html", "frontend", "jquery", "typescript",
            "web", "ui", "automata"
        ],
    },
    "sql_data": {
        "query_signals": [
            "sql", "data analyst", "data engineer",
            "database", "postgresql", "mysql", "oracle",
            "etl", "bi ", "business intelligence",
            "tableau", "power bi", "spark", "hadoop",
            "data scientist", "analytics"
        ],
        "catalog_boost_terms": [
            "sql", "database", "data", "etl", "analytics",
            "tableau", "oracle", "mysql", "postgresql",
            "numerical", "statistics", "hadoop", "spark",
            "queries", "tables", "aggregation", "server",
            "sql server", "filtering", "grouping"
        ],
    },
    "sales": {
        "query_signals": [
            "sales", "account executive", "account manager",
            "bdr", "sdr", "business development",
            "revenue", "quota", "pipeline", "crm"
        ],
        "catalog_boost_terms": [
            "sales", "customer", "service",
            "communication", "opq", "motivation",
            "personality", "behavior"
        ],
    },
    "support_contact": {
        "query_signals": [
            "customer support", "customer service",
            "contact center", "call center", "helpdesk",
            "help desk", "support agent", "support role",
            "inbound", "outbound", "customer success",
            "tier 1", "tier 2", "desktop support",
            "technical support", "service desk"
        ],
        "catalog_boost_terms": [
            "customer", "service", "contact center",
            "call", "support", "simulation", "phone",
            "svar", "spoken", "entry level", "retail",
            "communication", "verbal", "written"
        ],
    },
    "personality": {
        "query_signals": [
            "personality", "behaviour", "behavior",
            "culture fit", "values", "soft skills",
            "emotional intelligence", "eq",
            "motivation", "engagement", "wellbeing",
            "trait", "competency", "competencies"
        ],
        "catalog_boost_terms": [
            "personality", "opq", "behavior", "behaviour",
            "motivation", "competency", "values",
            "trait", "occupational"
        ],
    },
    "graduate": {
        "query_signals": [
            "graduate", "entry level", "fresh", "intern",
            "trainee", "campus", "new grad", "junior"
        ],
        "catalog_boost_terms": [
            "graduate", "entry level", "trainee",
            "scenarios", "situational", "judgment"
        ],
    },
    "cognitive_ability": {
        "query_signals": [
            "cognitive", "reasoning", "aptitude",
            "numerical", "verbal", "deductive", "inductive",
            "abstract", "intelligence", "iq"
        ],
        "catalog_boost_terms": [
            "verify", "reasoning", "ability", "aptitude",
            "numerical", "verbal", "deductive", "inductive",
            "cognitive", "g+"
        ],
    },
}


def build_documents(assessments):
    """Concatenate all text fields so TF-IDF has maximum signal."""
    docs = []
    for a in assessments:
        text = " ".join([
            a.get("name", ""),
            a.get("description", ""),
            " ".join(a.get("job_levels", [])),
            " ".join(a.get("keys", [])),
            " ".join(a.get("languages", [])),
            a.get("duration", ""),
        ])
        docs.append(text)
    return docs


def keyword_boost(query: str, assessment: dict) -> float:
    """
    For each role-category whose query_signals appear in the query,
    count how many catalog_boost_terms appear in the assessment text
    and add a proportional boost.
    """
    query_lower = query.lower()
    assessment_text = " ".join([
        assessment.get("name", ""),
        assessment.get("description", ""),
        " ".join(assessment.get("keys", [])),
    ]).lower()

    total_boost = 0.0

    for category, cfg in ROLE_KEYWORD_MAP.items():
        # Check if this query is in this category
        if not any(sig in query_lower for sig in cfg["query_signals"]):
            continue

        # Count catalog term hits
        hits = sum(
            1 for term in cfg["catalog_boost_terms"]
            if term in assessment_text
        )
        if hits > 0:
            # Normalise: max boost per category = 0.5
            boost = min(0.5, hits * 0.1)
            total_boost += boost

    return total_boost


def rank_assessments(query: str, assessments: list, top_k: int = 10) -> list:
    if not assessments:
        return []

    documents = build_documents(assessments)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),   # bigrams help: "contact center", "entry level"
        min_df=1,
    )
    all_texts = documents + [query]
    tfidf_matrix = vectorizer.fit_transform(all_texts)

    query_vector = tfidf_matrix[-1]
    assessment_vectors = tfidf_matrix[:-1]

    similarities = cosine_similarity(
        query_vector, assessment_vectors
    ).flatten()

    scored = []
    for sim, assessment in zip(similarities, assessments):
        score = sim + keyword_boost(query, assessment)
        scored.append((score, assessment))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:top_k]]
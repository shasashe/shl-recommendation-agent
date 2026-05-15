"""
recommendation_service.py

Key fix vs original:
- test_type is now a short letter code (A, K, P, B, S, C, D)
  not the full key string like "Knowledge & Skills".
  The evaluator schema expects the short code.
"""

from app.services.catalog_service import catalog_service
from app.utils.ranker import rank_assessments


KEY_TO_CODE = {
    "Ability & Aptitude": "A",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Biodata & Situational Judgment": "B",
    "Simulations": "S",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
}


def clean_url(url: str) -> str:
    return "".join(url.split())


def keys_to_test_type(keys: list) -> str:
    codes = sorted(set(KEY_TO_CODE.get(k, "?") for k in keys))
    return ",".join(codes) if codes else "?"


def get_recommendations(query: str) -> list[dict]:
    assessments = catalog_service.get_all_assessments()
    ranked = rank_assessments(query=query, assessments=assessments, top_k=10)

    results = []
    for item in ranked:
        results.append({
            "name": item.get("name", ""),
            "url": clean_url(item.get("url", item.get("link", ""))),
            "test_type": keys_to_test_type(item.get("keys", [])),
            # Extra fields for LLM context (not in API response but used internally)
            "description": item.get("description", ""),
            "duration": item.get("duration", ""),
            "job_levels": item.get("job_levels", []),
            "languages": item.get("languages", []),
        })

    return results

        
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List

from app.services.catalog_service import catalog_service
from app.services.recommendation_service import get_recommendations


router = APIRouter()


# =========================
# Request Models
# =========================

class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]


# =========================
# Guardrails
# =========================

REFUSAL_PATTERNS = [
    "medical advice",
    "legal advice",
    "investment advice",
    "crypto prediction",
    "stock prediction",
    "diagnose disease",
]

VAGUE_EXACT = [
    "assessment",
    "test",
    "i need an assessment",
    "i need a test",
    "need assessment",
    "need a test",
    "recommend assessment",
    "recommend a test",
]


def should_refuse(text: str) -> bool:

    text = text.lower()

    for pattern in REFUSAL_PATTERNS:
        if pattern in text:
            return True

    return False


def is_vague_query(text: str) -> bool:

    text = text.lower().strip()

    if text in VAGUE_EXACT:
        return True

    word_count = len(text.split())

    if word_count <= 4 and (
        "assessment" in text
        or "test" in text
    ):
        return True

    return False


# =========================
# Comparison Logic
# =========================

def find_assessment_by_name(name: str):

    catalog = catalog_service.get_all_assessments()

    name_lower = name.lower()

    # Exact match first
    for item in catalog:

        if item["name"].lower() == name_lower:
            return item

    # Partial match fallback
    for item in catalog:

        if name_lower in item["name"].lower():
            return item

    return None


def handle_comparison(user_text: str):

    text = user_text.lower()

    if "compare" not in text:
        return None

    catalog = catalog_service.get_all_assessments()

    matched = []

    for item in catalog:

        item_name = item["name"].lower()

        important_tokens = [
            token
            for token in item_name.split()
            if len(token) > 3
        ]

        for token in important_tokens:

            if token in text:

                matched.append(item)
                break

    # Remove duplicates
    unique = []

    seen = set()

    for item in matched:

        if item["name"] not in seen:

            unique.append(item)
            seen.add(item["name"])

    if len(unique) < 2:

        return {
            "reply": (
                "I could not identify two SHL "
                "assessments to compare."
            ),
            "recommendations": [],
            "end_of_conversation": False
        }

    a = unique[0]
    b = unique[1]

    desc_a = a.get("description", "No description available.")
    desc_b = b.get("description", "No description available.")

    reply = (
        f"{a['name']} focuses on: {desc_a}\n\n"
        f"{b['name']} focuses on: {desc_b}"
    )

    return {
        "reply": reply,
        "recommendations": [],
        "end_of_conversation": False
    }


# =========================
# Main Chat Endpoint
# =========================

@router.post("/chat")
async def chat(request: ChatRequest):

    latest_message = request.messages[-1].content.strip()

    # =========================
    # Refusal Guard
    # =========================

    if should_refuse(latest_message):

        return {
            "reply": (
                "I can only assist with "
                "SHL assessment recommendations."
            ),
            "recommendations": [],
            "end_of_conversation": False
        }

    # =========================
    # Clarification Guard
    # =========================

    if is_vague_query(latest_message):

        return {
            "reply": (
                "Could you share more details "
                "about the role, required skills, "
                "seniority level, or hiring goals?"
            ),
            "recommendations": [],
            "end_of_conversation": False
        }

    # =========================
    # Comparison Handling
    # =========================

    comparison_result = handle_comparison(latest_message)

    if comparison_result:
        return comparison_result

    # =========================
    # Recommendation Retrieval
    # =========================

    recommendations = get_recommendations(
        latest_message,
        top_k=10
    )

    # =========================
    # No Results
    # =========================

    if not recommendations:

        return {
            "reply": (
                "I could not find relevant SHL "
                "assessments for this request."
            ),
            "recommendations": [],
            "end_of_conversation": False
        }

    # =========================
    # Deterministic Response
    # =========================

    top_names = [
        r["name"]
        for r in recommendations[:3]
    ]

    reply = (
        "Based on your hiring requirements, "
        "I recommend the following SHL assessments: "
        + ", ".join(top_names)
        + "."
    )

    return {
        "reply": reply,
        "recommendations": recommendations,
        "end_of_conversation": False
    }
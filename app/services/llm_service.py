"""
llm_service.py  —  Grok LLM wrapper.

Key fixes vs original:
1. ask_grok() now receives the full conversation history (not just
   the latest user message), so the LLM has context for refinement.
2. A `task` parameter controls what the LLM should do:
   "recommend", "compare", "confirm", "clarify".
3. The catalog context is formatted clearly with all fields.
4. Temperature lowered to 0.1 for more deterministic, factual replies.
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROK_API_KEY"),
    base_url="https://api.x.ai/v1",
)


def _format_catalog_context(catalog_items: list[dict]) -> str:
    lines = []
    for i, item in enumerate(catalog_items, 1):
        lines.append(
            f"{i}. {item['name']}\n"
            f"   URL: {item['url']}\n"
            f"   Type: {item['test_type']}\n"
            f"   Duration: {item.get('duration', 'N/A')}\n"
            f"   Description: {item.get('description', '')[:300]}\n"
        )
    return "\n".join(lines)


def _build_task_instruction(task: str) -> str:
    if task == "recommend":
        return (
            "The user needs assessment recommendations. "
            "Based on their requirements and the catalog items below, "
            "write a brief, professional reply (max 100 words) explaining "
            "your top picks and why they fit. "
            "Do NOT list URLs — those come separately."
        )
    elif task == "compare":
        return (
            "The user is asking to compare assessments. "
            "Using ONLY the catalog items provided, explain the key "
            "differences between the assessments they mentioned. "
            "Be factual and grounded in the descriptions. Max 150 words."
        )
    elif task == "confirm":
        return (
            "The user has confirmed the shortlist. "
            "Acknowledge their choice briefly and professionally. "
            "One or two sentences max."
        )
    else:
        return "Respond helpfully and concisely to the user's message."


def ask_grok(
    system_prompt: str,
    conversation: list,          # list of Message objects
    catalog_items: list[dict],
    task: str = "recommend",
) -> str:
    """
    Call Grok with the full conversation history + catalog context.
    Returns the assistant reply string.
    """
    catalog_context = _format_catalog_context(catalog_items)
    task_instruction = _build_task_instruction(task)

    # Build message history for the LLM
    history = []
    for msg in conversation:
        history.append({
            "role": msg.role,
            "content": msg.content,
        })

    # Append catalog + task as a system-side injection before the last user turn
    history.append({
        "role": "user",
        "content": (
            f"[CATALOG CONTEXT — use only these assessments]\n"
            f"{catalog_context}\n\n"
            f"[TASK] {task_instruction}"
        ),
    })

    try:
        response = client.chat.completions.create(
            model="grok-2-latest",
            messages=[
                {"role": "system", "content": system_prompt},
                *history,
            ],
            temperature=0.1,
            max_tokens=300,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        # Graceful fallback — still return valid reply
        if catalog_items:
            names = ", ".join(item["name"] for item in catalog_items[:3])
            return (
                f"Based on your requirements, I recommend: {names}. "
                f"Please see the shortlist below for details."
            )
        return "I was unable to generate a response. Please try again."

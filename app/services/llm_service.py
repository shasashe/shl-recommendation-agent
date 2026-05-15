import os

from openai import OpenAI


GROK_API_KEY = os.getenv(
    "GROK_API_KEY"
)


client = None

if GROK_API_KEY:

    client = OpenAI(
        api_key=GROK_API_KEY,
        base_url="https://api.x.ai/v1"
    )


def ask_grok(
    system_prompt,
    conversation,
    catalog_items,
    task="recommend"
):

    if client is None:

        return (
            "LLM service unavailable."
        )

    catalog_text = ""

    for item in catalog_items[:10]:

        catalog_text += f"""
Name: {item.get('name', '')}
Description: {item.get('description', '')}
URL: {item.get('url', '')}
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    for msg in conversation:

        messages.append({
            "role": msg.role,
            "content": msg.content
        })

    messages.append({
        "role": "system",
        "content": (
            f"Task: {task}\n\n"
            f"Catalog:\n{catalog_text}"
        )
    })

    response = client.chat.completions.create(
        model="grok-2-latest",
        messages=messages,
        temperature=0.2
    )

    return (
        response
        .choices[0]
        .message
        .content
    )
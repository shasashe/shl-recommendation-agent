import os
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("GROK_API_KEY"),
    base_url="https://api.x.ai/v1"
)

try:

    models = client.models.list()

    print("\n=== AVAILABLE MODELS ===")

    for model in models.data:
        print(model.id)

    print("========================\n")

except Exception as e:

    print("MODEL LIST ERROR:", str(e))


def ask_grok(*args, **kwargs):

    return "Debug mode active."
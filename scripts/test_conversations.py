import json
import os
import requests


API_URL = "http://127.0.0.1:8000/chat"


def evaluate_trace(trace_path):

    with open(trace_path, "r", encoding="utf-8") as f:

        trace = json.load(f)

    payload = {
        "messages": trace["conversation"]
    }

    response = requests.post(
        API_URL,
        json=payload
    )

    data = response.json()

    recommendations = data.get(
        "recommendations",
        []
    )

    returned_names = [
        r["name"]
        for r in recommendations
    ]

    expected = trace.get(
        "expected",
        []
    )

    # HANDLE NON-RECOMMENDATION TESTS

    if len(expected) == 0:

        return {
            "trace": os.path.basename(
                trace_path
            ),
            "recall": "N/A",
            "hits": 0,
            "expected": 0
        }

    hits = 0

    for expected_name in expected:

        for returned in returned_names:

            if expected_name.lower() in returned.lower():

                hits += 1
                break

    recall = hits / len(expected)

    return {
        "trace": os.path.basename(
            trace_path
        ),
        "recall": recall,
        "hits": hits,
        "expected": len(expected)
    }


def run_all_tests():

    folder = "tests/conversations"

    files = [
        f for f in os.listdir(folder)
        if f.endswith(".json")
    ]

    results = []

    for file in files:

        path = os.path.join(
            folder,
            file
        )

        result = evaluate_trace(path)

        results.append(result)

    print("\n===== RESULTS =====\n")

    valid_recalls = []

    for r in results:

        print(f"Trace: {r['trace']}")
        print(f"Recall@10: {r['recall']}")
        print(f"Hits: {r['hits']}")
        print()

        if isinstance(
            r["recall"],
            float
        ):

            valid_recalls.append(
                r["recall"]
            )

    if valid_recalls:

        mean_recall = (
            sum(valid_recalls)
            / len(valid_recalls)
        )

        print(
            f"Mean Recall@10: "
            f"{mean_recall:.2f}"
        )


if __name__ == "__main__":

    run_all_tests()
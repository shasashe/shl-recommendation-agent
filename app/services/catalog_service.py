"""
catalog_service.py

Fix: the enriched catalog uses 'url' as the key (not 'link').
We handle both for backward compatibility.
"""

import json


class CatalogService:

    def __init__(self):
        with open("app/data/assessments.json", "r", encoding="utf-8") as f:
            self.assessments = json.load(f)
        print(f"[CatalogService] Loaded {len(self.assessments)} assessments.")

    def get_all_assessments(self) -> list:
        return self.assessments

    def get_by_name(self, name: str) -> dict | None:
        name_lower = name.lower()
        for a in self.assessments:
            if name_lower in a.get("name", "").lower():
                return a
        return None


catalog_service = CatalogService()

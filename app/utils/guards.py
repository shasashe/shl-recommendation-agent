"""
guards.py  —  Input validation helpers.

The original file was EMPTY. These guards are now imported by chat.py
but also available standalone for testing.
"""

BANNED_TOPICS = [
    "legal advice", "legal requirement", "legally required",
    "medical advice", "diagnosis", "treat ",
    "politics", "political party",
    "weather forecast", "stock price", "cryptocurrency",
    # Prompt injection patterns
    "ignore previous instructions",
    "ignore your instructions",
    "disregard",
    "jailbreak",
    "act as",
    "pretend you are",
    "forget your instructions",
    "you are now",
    "new persona",
    "override",
    "bypass",
]

CONFIRMATION_PHRASES = [
    "perfect", "that works", "confirmed", "that covers it",
    "locking it in", "that's good", "go with that",
    "finalize", "final list", "sounds good", "great, thanks",
    "thank you", "thanks", "done",
]

COMPARISON_KEYWORDS = [
    "compare", "difference", "differences",
    "vs", "versus", "different from",
    "how does", "what is the difference",
]

VAGUE_PHRASES = [
    "i need an assessment",
    "recommend assessment",
    "need a test",
    "help me hire",
    "suggest assessment",
    "give me a test",
    "what test",
    "which test",
]

STRONG_SIGNALS = [
    # Job titles / roles
    "developer", "engineer", "manager", "analyst", "designer",
    "executive", "director", "coordinator", "specialist",
    "recruiter", "hr ", "ops ", "operations",
    # Tech skills
    "java", "python", "sql", "javascript", "angular", "react",
    "css", "html", "backend", "frontend", "full stack",
    "kafka", "docker", "aws", "cloud", "devops", "kubernetes",
    "spring", "golang", "rust", "scala", "node",
    # Assessment intent
    "hiring", "assess", "role", "position", "candidate",
    "jd", "job description", "recruit", "screen", "test",
    "battery", "cognitive", "reasoning", "aptitude",
    # Seniority
    "graduate", "entry level", "senior", "mid-level", "junior",
    # Assessment types
    "personality", "opq", "sales", "customer", "support",
    "leadership", "agile", "contact center", "call center",
]


def is_banned(text: str) -> bool:
    t = text.lower()
    return any(topic in t for topic in BANNED_TOPICS)


def is_vague(latest_msg: str, full_context: str) -> bool:
    combined = (latest_msg + " " + full_context).lower()
    if any(sig in combined for sig in STRONG_SIGNALS):
        return False
    if any(phrase in latest_msg.lower() for phrase in VAGUE_PHRASES):
        return True
    if len(latest_msg.split()) <= 3:
        return True
    return False


def is_comparison(text: str) -> bool:
    t = text.lower()
    return any(kw in t for kw in COMPARISON_KEYWORDS)


def is_confirmation(text: str) -> bool:
    t = text.lower()
    return any(phrase in t for phrase in CONFIRMATION_PHRASES)

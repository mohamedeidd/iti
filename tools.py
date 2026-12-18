"""The two functions the advisor can execute and their JSON schemas."""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

SEARCH = "search_university_docs"
GPA = "calculate_gpa"

TOOLS = [
    {"type": "function", "function": {
        "name": SEARCH,
        "description": "Find university facts in the active guide. Include the course in follow-ups.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "A standalone question about the guide."}
        }, "required": ["query"], "additionalProperties": False}
    }},
    {"type": "function", "function": {
        "name": GPA,
        "description": "Compute a weighted GPA from explicit grade points and credit hours.",
        "parameters": {"type": "object", "properties": {
            "courses": {"type": "array", "minItems": 1, "items": {
                "type": "object", "properties": {
                    "grade_points": {"type": "number", "minimum": 0, "maximum": 4},
                    "credits": {"type": "number", "exclusiveMinimum": 0}
                }, "required": ["grade_points", "credits"], "additionalProperties": False}}
        }, "required": ["courses"], "additionalProperties": False}
    }},
]


def calculate_gpa(courses):
    if not isinstance(courses, list) or not courses:
        raise ValueError("Provide the grade points and credit hours for each course.")
    total = Decimal(0)
    weighted = Decimal(0)
    for item in courses:
        try:
            grade = Decimal(str(item["grade_points"]))
            credits = Decimal(str(item["credits"]))
        except (InvalidOperation, TypeError, KeyError) as exc:
            raise ValueError("Each course needs numeric grade points and credits.") from exc
        if not grade.is_finite() or not 0 <= grade <= 4:
            raise ValueError("Use grade points from 0 to 4 for every course.")
        if not credits.is_finite() or credits <= 0:
            raise ValueError("Each course must have more than zero credits.")
        weighted += grade * credits
        total += credits
    value = (weighted / total).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return {"gpa": str(value), "weighted_points": str(weighted), "credits": str(total)}


def search_university_docs(query, index):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Please enter a question about the guide.")
    return [{"source": c.source, "section": c.section, "text": c.text}
            for c in index.search(query)]

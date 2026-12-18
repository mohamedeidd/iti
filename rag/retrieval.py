"""Small, in-memory hybrid index. No vector database or retrieval framework."""
import math
import re
from collections import Counter

from provider import ModelError

STOP = set("""a an the am i me my it its that this are is was of for in to be on by as and
or do does did has had have if from about need what how why can would could tell please
minimum maximum many much with not at per before after must should get give student
students university northstar guide sample policy policies requirement requirements
course courses information you your want know there s only""".split())
ALIASES = {
    "credits": "credit", "prerequisites": "prerequisite", "prereqs": "prerequisite",
    "prereq": "prerequisite", "register": "registration", "registering": "registration",
    "enroll": "registration", "enrol": "registration", "enrollment": "registration",
    "graduate": "graduation", "attend": "attendance", "absences": "attendance",
    "absence": "attendance", "skip": "attendance", "advisor": "advising",
    "adviser": "advising", "hours": "hour", "semesters": "semester",
    "location": "where", "calculate": "calculation",
    "calculated": "calculation", "required": "require",
}


def terms(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    return [ALIASES.get(w, w) for w in words if w not in STOP]


def cosine(a, b):
    # Both the sparse and dense vectors are normalized when constructed.
    if isinstance(a, dict):
        return sum(value * b.get(word, 0) for word, value in a.items())
    return sum(x * y for x, y in zip(a, b))


class GuideIndex:
    def __init__(self, chunks, provider=None):
        self.chunks = chunks
        self.provider = provider
        texts = [c.section + "\n" + c.text for c in chunks]
        frequency = Counter(w for text in texts for w in set(terms(text)))
        self.idf = {w: 1 + math.log((len(texts) + 1) / (n + 1))
                    for w, n in frequency.items()}
        self.lexical = [self.vector(t) for t in texts]
        self.dense = provider.embed(texts) if provider else []

    def vector(self, text):
        weights = {w: (1 + math.log(n)) * self.idf[w]
                   for w, n in Counter(terms(text)).items() if w in self.idf}
        norm = math.sqrt(sum(x*x for x in weights.values())) or 1
        return {w: x/norm for w, x in weights.items()}

    def course_in(self, text):
        # A course mentioned first is usually the registration target.
        matches = []
        for c in self.chunks:
            for label in (c.course, c.code):
                if label:
                    found = re.search(r"\b" + re.escape(label) + r"\b", text, re.I)
                    if found:
                        matches.append((found.start(), c))
        return min(matches, key=lambda m: m[0])[1] if matches else None

    def search(self, query, k=3):
        words = self.vector(query)
        target = self.course_in(query)
        dense = self.provider.embed([query], query=True)[0] if self.dense else []
        if dense and len(dense) != len(self.dense[0]):
            raise ModelError("Embedding model changed. Reload the guide.")
        if target and re.search(r"\b(fees?|cost|price|scholarships?|tuition|deadlines?|instructor|professor|exam date)\b",
                                query, re.I):
            topics = set(terms(query)) - set(terms(target.course + " " + target.code))
            if not topics.intersection(self.idf):
                return []
            target = None
        if not words and not target:
            return []
        # A generic field alone is not enough to identify a course or policy.
        if not target and set(words) <= {"credit", "prerequisite"}:
            return []
        if re.search(r"\b[a-z]{2,}\d{3,}\b", query, re.I) and not target:
            return []
        ranked = []
        for i, c in enumerate(self.chunks):
            lexical = cosine(words, self.lexical[i])
            semantic = cosine(dense, self.dense[i]) if dense else 0
            # Prevent a stray reference to 'policy' from answering an unknown topic.
            if not lexical and semantic < 0.77 and c is not target:
                continue
            score = 0.55 * lexical + 0.45 * semantic if dense else lexical
            if c is target:
                score += 0.7
            if "registration" in words and "registration" in terms(c.section):
                score += 0.32
            if "attendance" in words and "attendance" in terms(c.section):
                score += 0.3
            ranked.append((score, c))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        if not ranked:
            return []
        # Keep unrelated course rows out of the model context. A matching row
        # contains the complete prerequisite list, with names expanded at load time.
        if target and not {"semester", "attendance"}.intersection(words):
            related = [c for _, c in ranked if "registration" in terms(c.section)]
            return ([target] + (related[:1] if "registration" in words else []))[:k]
        if "attendance" in words:
            policy = [c for _, c in ranked if "attendance" in terms(c.section)]
            if policy:
                return policy[:k]
        floor = 0.68 * ranked[0][0]
        return [chunk for score, chunk in ranked[:k] if score >= floor]

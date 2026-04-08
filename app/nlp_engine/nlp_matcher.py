import re
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.nlp_engine.resume_parser import clean_text, extract_skills

_MODEL = None


def get_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


def tfidf_keyword_match(resume_text: str, jd_text: str) -> tuple[float, list[str], list[str]]:
    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=500)
    matrix = vectorizer.fit_transform([resume_clean, jd_clean])
    sim = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]

    features = vectorizer.get_feature_names_out()
    jd_vec = matrix[1].toarray()[0]
    resume_tokens = set(resume_clean.split())

    top_indices = np.argsort(jd_vec)[-35:]
    jd_keywords = [features[idx] for idx in top_indices if jd_vec[idx] > 0]

    missing = [kw for kw in jd_keywords if not _keyword_exists_in_resume(kw, resume_tokens)]
    keyword_match = max(0.0, (1 - len(missing) / max(len(jd_keywords), 1)) * 100)

    return max(sim * 100, keyword_match), jd_keywords, missing


def semantic_similarity(resume_text: str, jd_text: str) -> float:
    model = get_model()
    embeddings = model.encode([resume_text, jd_text])
    sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return float(max(0.0, min(sim * 100, 100.0)))


def skill_gap(resume_text: str, jd_text: str) -> tuple[float, list[str]]:
    resume_skills = set(extract_skills(resume_text))
    jd_skills = set(extract_skills(jd_text))
    missing = sorted(jd_skills - resume_skills)
    match_pct = 100.0 if not jd_skills else ((len(jd_skills) - len(missing)) / len(jd_skills)) * 100
    return max(0.0, min(match_pct, 100.0)), missing


def action_verb_strength(text: str) -> float:
    verbs = {
        "led", "built", "designed", "improved", "optimized", "launched", "created", "delivered", "owned", "scaled",
        "implemented", "developed", "architected", "analyzed", "increased", "reduced",
    }
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    if not words:
        return 0.0
    count = sum(word in verbs for word in words)
    return min((count / max(len(words), 1)) * 1000, 100.0)


def grammar_quality(text: str) -> float:
    sentences = [s.strip() for s in re.split(r"[.!?]", text) if s.strip()]
    if not sentences:
        return 50.0
    proper_capitalized = sum(1 for s in sentences if s and s[0].isupper())
    avg_len = sum(len(s.split()) for s in sentences) / len(sentences)
    length_score = 100.0 - min(abs(avg_len - 18) * 2.5, 40)
    cap_score = (proper_capitalized / len(sentences)) * 100
    return max(0.0, min((length_score * 0.5 + cap_score * 0.5), 100.0))


def formatting_score(text: str) -> float:
    lines = [line for line in text.splitlines() if line.strip()]
    bullets = sum(1 for ln in lines if ln.strip().startswith(("-", "•", "*")))
    sections = sum(1 for ln in lines if ln.isupper() or ln.lower() in {"summary", "experience", "education", "skills"})
    base = min(len(lines) / 2.5, 40) + min(bullets * 2, 30) + min(sections * 6, 30)
    return max(0.0, min(base, 100.0))


def _keyword_exists_in_resume(keyword: str, resume_tokens: set[str]) -> bool:
    parts = keyword.split()
    return all(part in resume_tokens for part in parts)


def experience_relevance(resume_text: str, jd_text: str) -> float:
    weights = {
        "years": 8,
        "senior": 5,
        "manager": 4,
        "engineer": 4,
        "analyst": 4,
        "lead": 5,
    }
    jd_clean = clean_text(jd_text)
    resume_clean = clean_text(resume_text)
    score = 40.0
    for token, wt in weights.items():
        if token in jd_clean and token in resume_clean:
            score += wt
    return min(score, 100.0)


def build_role_recommendation(scores: dict[str, Any]) -> str:
    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ordered[0][0] if ordered else "software engineer"

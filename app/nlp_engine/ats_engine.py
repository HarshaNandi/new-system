import json
import os
from typing import Any

from openai import OpenAI

from app.nlp_engine.nlp_matcher import (
    action_verb_strength,
    experience_relevance,
    formatting_score,
    grammar_quality,
    semantic_similarity,
    skill_gap,
    tfidf_keyword_match,
)


def analyze_resume_against_jd(resume_text: str, jd_text: str) -> dict[str, Any]:
    keyword_match, _, missing_keywords = tfidf_keyword_match(resume_text, jd_text)
    semantic_score = semantic_similarity(resume_text, jd_text)
    skill_match, skill_gap_keywords = skill_gap(resume_text, jd_text)
    exp_rel = experience_relevance(resume_text, jd_text)
    grammar = grammar_quality(resume_text)
    formatting = formatting_score(resume_text)
    action_score = action_verb_strength(resume_text)

    ats_score = (
        0.4 * keyword_match
        + 0.3 * semantic_score
        + 0.2 * formatting
        + 0.1 * grammar
    )

    recommendations = generate_recommendations(resume_text, jd_text, missing_keywords, action_score)

    return {
        "ats_score": round(min(100.0, ats_score), 2),
        "keyword_match": round(keyword_match, 2),
        "skill_gap": round(100 - skill_match, 2),
        "semantic_similarity": round(semantic_score, 2),
        "experience_relevance": round(exp_rel, 2),
        "grammar_score": round(grammar, 2),
        "formatting_score": round(formatting, 2),
        "action_verb_strength": round(action_score, 2),
        "missing_keywords": sorted(set(missing_keywords + skill_gap_keywords))[:50],
        "recommendations": recommendations,
    }


def generate_recommendations(resume_text: str, jd_text: str, missing_keywords: list[str], action_score: float) -> list[str]:
    heuristic = []
    if missing_keywords:
        heuristic.append(f"Add missing keywords naturally in experience bullets: {', '.join(missing_keywords[:10])}.")
    if action_score < 35:
        heuristic.append("Use stronger action verbs like 'led', 'designed', 'optimized', and 'launched'.")
    if len(resume_text.split()) < 250:
        heuristic.append("Expand project impact with quantified outcomes and business value.")
    heuristic.append("Tailor professional summary to directly mirror JD role expectations.")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return heuristic

    try:
        client = OpenAI(api_key=api_key)
        prompt = (
            "You are an ATS expert. Return a JSON array of 6 concise resume optimization recommendations. "
            f"Job Description: {jd_text[:2500]}\nResume: {resume_text[:2500]}\n"
            f"Missing Keywords: {', '.join(missing_keywords[:20])}"
        )
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        content = response.choices[0].message.content or "[]"
        parsed = json.loads(content)
        if isinstance(parsed, list) and parsed:
            return [str(item) for item in parsed[:8]]
    except Exception:
        pass

    return heuristic

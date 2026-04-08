import io
import re
from collections import Counter
from typing import Any

import docx
import nltk
import pdfplumber
import spacy
from PyPDF2 import PdfReader

nltk.download("stopwords", quiet=True)
STOPWORDS = set(nltk.corpus.stopwords.words("english"))

SKILL_KEYWORDS = {
    "python", "java", "sql", "postgresql", "docker", "kubernetes", "fastapi", "django", "flask",
    "aws", "azure", "gcp", "machine learning", "deep learning", "nlp", "pandas", "numpy", "tableau",
    "power bi", "react", "node", "git", "terraform", "spark", "hadoop", "scikit-learn", "tensorflow",
}

try:
    NLP = spacy.load("en_core_web_sm")
except Exception:
    NLP = spacy.blank("en")


def extract_text(file_bytes: bytes, filename: str) -> str:
    ext = filename.lower().split(".")[-1]
    if ext == "pdf":
        text = _extract_pdf(file_bytes)
    elif ext == "docx":
        text = _extract_docx(file_bytes)
    else:
        raise ValueError("Only PDF and DOCX files are supported")
    return text.strip()


def _extract_pdf(file_bytes: bytes) -> str:
    text_parts: list[str] = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            text_parts.append(page.extract_text() or "")

    if not any(text_parts):
        reader = PdfReader(io.BytesIO(file_bytes))
        text_parts = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(text_parts)


def _extract_docx(file_bytes: bytes) -> str:
    file_obj = io.BytesIO(file_bytes)
    document = docx.Document(file_obj)
    return "\n".join(paragraph.text for paragraph in document.paragraphs)


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text.lower())
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [token for token in text.split() if token not in STOPWORDS]
    return " ".join(tokens)


def parse_resume(text: str) -> dict[str, Any]:
    doc = NLP(text)
    entities = {"name": "", "email": "", "phone": ""}

    emails = re.findall(r"[\w\.-]+@[\w\.-]+", text)
    phones = re.findall(r"(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{3}\)?[\s\-]?)?\d{3}[\s\-]?\d{4}", text)
    entities["email"] = emails[0] if emails else ""
    entities["phone"] = phones[0] if phones else ""

    for ent in getattr(doc, "ents", []):
        if ent.label_ == "PERSON" and not entities["name"]:
            entities["name"] = ent.text

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not entities["name"] and lines:
        entities["name"] = lines[0]

    skills = extract_skills(text)
    sections = _extract_sections(text)

    return {
        **entities,
        "skills": skills,
        "education": sections.get("education", []),
        "work_experience": sections.get("experience", []),
        "projects": sections.get("projects", []),
        "certifications": sections.get("certifications", []),
        "achievements": sections.get("achievements", []),
    }


def extract_skills(text: str) -> list[str]:
    cleaned = clean_text(text)
    found = [skill for skill in SKILL_KEYWORDS if skill in cleaned]
    token_freq = Counter(cleaned.split())
    top_tokens = [token for token, count in token_freq.items() if count >= 3 and len(token) > 3]
    return sorted(set(found + top_tokens[:15]))


def _extract_sections(text: str) -> dict[str, list[str]]:
    lowered = text.lower()
    mapper = {
        "education": ["education", "academic"],
        "experience": ["experience", "employment", "work history"],
        "projects": ["projects", "project"],
        "certifications": ["certifications", "certificates"],
        "achievements": ["achievements", "awards", "accomplishments"],
    }
    output: dict[str, list[str]] = {k: [] for k in mapper}
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    current = None
    for line in lines:
        lline = line.lower()
        matched = None
        for section, keys in mapper.items():
            if any(k in lline for k in keys) and len(line) < 80:
                matched = section
                break
        if matched:
            current = matched
            continue
        if current:
            output[current].append(line)

    if not any(output.values()):
        output["experience"] = lines[:8]
    return output

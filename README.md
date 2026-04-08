# AI Resume Tracker + ATS Analyzer

Production-ready FastAPI web app for resume parsing, ATS scoring, AI recommendations, and job application tracking.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload
```

## Docker

```bash
docker compose up --build
```

## Features
- JWT auth with secure password hashing
- Resume upload (PDF/DOCX) and NLP parsing (spaCy + NLTK)
- ATS scoring engine (TF-IDF + cosine + sentence-transformers embeddings)
- AI optimization recommendations with OpenAI fallback heuristics
- Job application tracker with lifecycle statuses
- Analytics dashboard for ATS and application outcomes

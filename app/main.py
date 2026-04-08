from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from app.database.database import Base, engine
from app.routers.routes import router

load_dotenv()

Base.metadata.create_all(bind=engine)

app = FastAPI(title="AI Resume Tracker + ATS Analyzer", version="1.0.0")

static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")

app.include_router(router)

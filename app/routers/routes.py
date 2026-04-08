from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.auth import create_access_token, hash_password, verify_password
from app.database.database import get_db
from app.models.models import ATSReport, ApplicationStatus, JobApplication, Resume, User
from app.nlp_engine.ats_engine import analyze_resume_against_jd
from app.nlp_engine.nlp_matcher import build_role_recommendation, semantic_similarity
from app.nlp_engine.resume_parser import extract_text, parse_resume
from app.services.analytics_service import build_dashboard_metrics
from app.utils.deps import get_current_user
from app.utils.schemas import ApplicationCreate, ApplicationUpdate, LoginRequest, SignupRequest

templates = Jinja2Templates(directory=str(Path(__file__).resolve().parents[1] / "templates"))
router = APIRouter()


@router.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})


@router.get("/signup", response_class=HTMLResponse)
def signup_page(request: Request):
    return templates.TemplateResponse("signup.html", {"request": request})


@router.post("/signup")
def signup(payload: SignupRequest, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == payload.email).first()
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")
    user = User(full_name=payload.full_name, email=payload.email, hashed_password=hash_password(payload.password))
    db.add(user)
    db.commit()
    return {"message": "Signup successful"}


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})


@router.post("/login")
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_access_token(user.email)
    response = JSONResponse({"message": "Login successful"})
    response.set_cookie("access_token", token, httponly=True, samesite="lax")
    return response


@router.get("/logout")
def logout():
    response = RedirectResponse(url="/", status_code=status.HTTP_302_FOUND)
    response.delete_cookie("access_token")
    return response


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    resumes = db.query(Resume).filter(Resume.user_id == user.id).order_by(Resume.created_at.desc()).all()
    reports = (
        db.query(ATSReport)
        .join(Resume, Resume.id == ATSReport.resume_id)
        .filter(Resume.user_id == user.id)
        .order_by(ATSReport.created_at.desc())
        .all()
    )
    applications = db.query(JobApplication).filter(JobApplication.user_id == user.id).all()
    metrics = build_dashboard_metrics(resumes, applications, reports)
    return templates.TemplateResponse(
        "dashboard.html",
        {"request": request, "user": user, "resumes": resumes, "reports": reports[:5], "metrics": metrics},
    )


@router.get("/upload", response_class=HTMLResponse)
def upload_page(request: Request, user: User = Depends(get_current_user)):
    return templates.TemplateResponse("upload.html", {"request": request, "user": user})


@router.post("/upload")
async def upload_resume(
    file: UploadFile = File(...),
    target_role: str = Form(default="software engineer"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    contents = await file.read()
    text = extract_text(contents, file.filename)
    parsed = parse_resume(text)
    resume = Resume(user_id=user.id, filename=file.filename, content=text, parsed_data=parsed, target_role=target_role)
    db.add(resume)
    db.commit()
    db.refresh(resume)
    return {"message": "Resume uploaded successfully", "resume_id": resume.id, "parsed_data": parsed}


@router.get("/ats/{resume_id}", response_class=HTMLResponse)
def ats_page(resume_id: int, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    resume = db.query(Resume).filter(Resume.id == resume_id, Resume.user_id == user.id).first()
    if not resume:
        raise HTTPException(status_code=404, detail="Resume not found")
    reports = db.query(ATSReport).filter(ATSReport.resume_id == resume_id).order_by(ATSReport.created_at.desc()).all()
    return templates.TemplateResponse("ats.html", {"request": request, "resume": resume, "reports": reports, "user": user})


@router.post("/ats/{resume_id}")
def run_ats(
    resume_id: int,
    job_title: str = Form(...),
    job_description: str = Form(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    resume = db.query(Resume).filter(Resume.id == resume_id, Resume.user_id == user.id).first()
    if not resume:
        raise HTTPException(status_code=404, detail="Resume not found")

    result = analyze_resume_against_jd(resume.content, job_description)

    report = ATSReport(
        resume_id=resume.id,
        job_title=job_title,
        job_description=job_description,
        ats_score=result["ats_score"],
        keyword_match=result["keyword_match"],
        skill_gap=result["skill_gap"],
        semantic_similarity=result["semantic_similarity"],
        experience_relevance=result["experience_relevance"],
        grammar_score=result["grammar_score"],
        formatting_score=result["formatting_score"],
        missing_keywords=result["missing_keywords"],
        recommendations=result["recommendations"],
    )
    db.add(report)
    db.commit()

    return result


@router.get("/tracker", response_class=HTMLResponse)
def tracker_page(request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    apps = db.query(JobApplication).filter(JobApplication.user_id == user.id).order_by(JobApplication.created_at.desc()).all()
    return templates.TemplateResponse("tracker.html", {"request": request, "applications": apps, "user": user})


@router.post("/api/tracker")
def create_application(payload: ApplicationCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    app = JobApplication(
        user_id=user.id,
        company=payload.company,
        role=payload.role,
        status=payload.status,
        job_link=payload.job_link,
        notes=payload.notes,
        ats_score=payload.ats_score,
        applied_on=datetime.utcnow() if payload.status in {ApplicationStatus.applied, ApplicationStatus.interview, ApplicationStatus.offer} else None,
    )
    db.add(app)
    db.commit()
    db.refresh(app)
    return app


@router.patch("/api/tracker/{application_id}")
def update_application(
    application_id: int,
    payload: ApplicationUpdate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    app = db.query(JobApplication).filter(JobApplication.id == application_id, JobApplication.user_id == user.id).first()
    if not app:
        raise HTTPException(status_code=404, detail="Application not found")
    app.status = payload.status
    app.notes = payload.notes
    if payload.status in {ApplicationStatus.applied, ApplicationStatus.interview, ApplicationStatus.offer} and not app.applied_on:
        app.applied_on = datetime.utcnow()
    db.commit()
    db.refresh(app)
    return app


@router.get("/analytics", response_class=HTMLResponse)
def analytics_page(request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    resumes = db.query(Resume).filter(Resume.user_id == user.id).all()
    reports = db.query(ATSReport).join(Resume).filter(Resume.user_id == user.id).all()
    applications = db.query(JobApplication).filter(JobApplication.user_id == user.id).all()
    metrics = build_dashboard_metrics(resumes, applications, reports)
    return templates.TemplateResponse("analytics.html", {"request": request, "metrics": metrics, "user": user})


@router.get("/recommend/{resume_id}")
def recommend_role(resume_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    resume = db.query(Resume).filter(Resume.id == resume_id, Resume.user_id == user.id).first()
    if not resume:
        raise HTTPException(status_code=404, detail="Resume not found")

    role_jds = {
        "software engineer": "Build scalable backend services, APIs, cloud infrastructure, and write clean Python code.",
        "data analyst": "Analyze datasets using SQL, dashboards, statistics, and business insights communication.",
        "business analyst": "Gather requirements, map business processes, define KPIs, and stakeholder reporting.",
        "product roles": "Define product roadmap, customer research, prioritization, A/B testing, and cross-functional delivery.",
    }

    role_scores = {role: semantic_similarity(resume.content, jd) for role, jd in role_jds.items()}
    best_role = build_role_recommendation(role_scores)
    return {"best_role": best_role, "scores": role_scores}

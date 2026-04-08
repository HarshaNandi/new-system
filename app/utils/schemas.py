from datetime import datetime
from typing import Optional

from pydantic import BaseModel, EmailStr

from app.models.models import ApplicationStatus


class SignupRequest(BaseModel):
    full_name: str
    email: EmailStr
    password: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class ApplicationCreate(BaseModel):
    company: str
    role: str
    status: ApplicationStatus = ApplicationStatus.saved
    job_link: Optional[str] = None
    notes: Optional[str] = None
    ats_score: Optional[float] = None


class ApplicationUpdate(BaseModel):
    status: ApplicationStatus
    notes: Optional[str] = None


class ApplicationResponse(BaseModel):
    id: int
    company: str
    role: str
    status: ApplicationStatus
    ats_score: Optional[float]
    created_at: datetime

    class Config:
        from_attributes = True

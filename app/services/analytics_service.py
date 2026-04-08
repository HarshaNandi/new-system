from collections import Counter

from app.models.models import ApplicationStatus, ATSReport, JobApplication


def build_dashboard_metrics(resumes, applications, reports):
    total_apps = len(applications)
    interview_count = sum(1 for a in applications if a.status == ApplicationStatus.interview)
    offer_count = sum(1 for a in applications if a.status == ApplicationStatus.offer)
    response_pct = (interview_count / total_apps * 100) if total_apps else 0
    interview_success = (offer_count / interview_count * 100) if interview_count else 0

    ats_scores = [r.ats_score for r in reports]
    skill_trend = [100 - r.skill_gap for r in reports]

    statuses = Counter(a.status.value for a in applications)

    return {
        "applications_count": total_apps,
        "response_pct": round(response_pct, 2),
        "interview_success_pct": round(interview_success, 2),
        "avg_ats_score": round(sum(ats_scores) / len(ats_scores), 2) if ats_scores else 0,
        "ats_trend": ats_scores[-10:],
        "skill_match_trend": skill_trend[-10:],
        "status_distribution": dict(statuses),
        "resume_count": len(resumes),
    }

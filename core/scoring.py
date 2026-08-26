import re
from typing import Dict, Any, List, Optional


def calculate_ats_quality_score(parsed_resume: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluate resume format quality, ATS readability, contact completeness,
    section segmentation, and quantifiable action verbs/metrics.
    """
    text = parsed_resume.get("raw_text", "")
    sections = parsed_resume.get("sections", {})
    contacts = parsed_resume.get("contacts", {})
    word_count = parsed_resume.get("word_count", 0)

    score = 0
    feedback = []

    # 1. Contact Information Completeness (Max 25 pts)
    contact_pts = 0
    if contacts.get("email"):
        contact_pts += 10
    else:
        feedback.append("Missing email address.")
        
    if contacts.get("phone"):
        contact_pts += 5
    else:
        feedback.append("Missing phone number.")
        
    if contacts.get("linkedin"):
        contact_pts += 5
    if contacts.get("github") or contacts.get("portfolio"):
        contact_pts += 5
        
    score += min(25, contact_pts)

    # 2. Section Structure Completeness (Max 25 pts)
    section_pts = 0
    if sections.get("skills"):
        section_pts += 8
    else:
        feedback.append("Explicit 'Skills' section not detected.")
        
    if sections.get("experience"):
        section_pts += 9
    else:
        feedback.append("Explicit 'Work Experience' section not detected.")
        
    if sections.get("education"):
        section_pts += 8
    else:
        feedback.append("Explicit 'Education' section not detected.")
        
    score += min(25, section_pts)

    # 3. Quantifiable Impact & Metrics (Max 25 pts)
    # Check for percentages, currency, numerical achievements (e.g. 25%, , 3x, 500+)
    metrics_pattern = r'\b(?:\d+%(?:\s+increase|\s+growth|\s+reduction)?|\$\d+[\d,.]*(?:k|m|b)?|\d+x|\d+\+?\s*(?:users|clients|requests|qps|rps|tps|projects|team members|engineers|microservices))\b'
    metric_matches = re.findall(metrics_pattern, text, re.IGNORECASE)
    
    if len(metric_matches) >= 5:
        score += 25
    elif len(metric_matches) >= 3:
        score += 18
    elif len(metric_matches) >= 1:
        score += 10
        feedback.append("Low use of quantified metrics (% or numbers). Add more measurable achievements.")
    else:
        score += 5
        feedback.append("No quantifiable metrics detected. Use metrics (e.g., 'Improved latency by 40%').")

    # 4. Length & Readability (Max 25 pts)
    if 250 <= word_count <= 1200:
        score += 25
    elif 150 <= word_count < 250:
        score += 15
        feedback.append("Resume appears somewhat brief. Consider expanding project details.")
    elif word_count > 1200:
        score += 15
        feedback.append("Resume is very lengthy. Consider condensing to 1-2 pages.")
    else:
        score += 5
        feedback.append("Resume is extremely short.")

    return {
        "ats_score": min(100, max(0, score)),
        "metrics_found_count": len(metric_matches),
        "feedback": feedback
    }


def calculate_experience_score(resume_years: float, jd_text: str) -> float:
    """Compare candidate's experience against required years in JD."""
    # Find required years in JD
    jd_years_pat = r'(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:experience|exp|hands-on)'
    matches = re.findall(jd_years_pat, jd_text, re.IGNORECASE)
    required_years = max([float(m) for m in matches]) if matches else 2.0  # default 2 yrs

    if resume_years >= required_years:
        return 100.0
    elif resume_years > 0:
        # Partial ratio
        return min(90.0, max(30.0, (resume_years / required_years) * 100.0))
    else:
        # If experience years were not explicitly stated as 'X years', grant baseline 70%
        return 70.0


def calculate_compatibility_score(
    parsed_resume: Dict[str, Any],
    jd_text: str,
    skill_comparison: Dict[str, Any],
    section_similarities: Dict[str, float],
    weights: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
    """
    Calculate comprehensive multi-dimensional compatibility score.
    Default weights:
    - 40% Semantic Vector Similarity
    - 30% Hard Technical Skills
    - 10% Soft Skills & Methodology
    - 10% Experience Level
    - 10% ATS Resume Quality
    """
    if weights is None:
        weights = {
            "semantic": 0.40,
            "hard_skills": 0.30,
            "soft_skills": 0.10,
            "experience": 0.10,
            "ats_quality": 0.10
        }

    # 1. Semantic Similarity Component (0-100)
    semantic_score = section_similarities.get("overall", 50.0)

    # 2. Skill Match Ratio (0-100)
    skill_match_ratio = skill_comparison.get("match_ratio", 50.0)

    # 3. ATS Quality Score (0-100)
    ats_eval = calculate_ats_quality_score(parsed_resume)
    ats_score = float(ats_eval["ats_score"])

    # 4. Experience Score
    # Extract years from resume text
    exp_info = parsed_resume.get("contacts", {})
    years_pat = r'(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:experience|exp)'
    res_matches = re.findall(years_pat, parsed_resume.get("raw_text", ""), re.IGNORECASE)
    resume_years = max([float(m) for m in res_matches]) if res_matches else 0.0
    experience_score = calculate_experience_score(resume_years, jd_text)

    # Soft skill score estimate based on soft skill presence
    soft_skills_score = skill_match_ratio  # or mapped to specific soft skill category overlap

    # Overall Composite Score Calculation
    overall_score = (
        (semantic_score * weights["semantic"]) +
        (skill_match_ratio * weights["hard_skills"]) +
        (soft_skills_score * weights["soft_skills"]) +
        (experience_score * weights["experience"]) +
        (ats_score * weights["ats_quality"])
    )

    overall_score = round(max(0.0, min(100.0, overall_score)), 1)

    # Tier Classification
    if overall_score >= 85:
        tier = "🌟 Top Tier Match"
        tier_color = "#10B981"
        tier_recommendation = "Strongly Recommended for Fast-Track Technical Interview."
    elif overall_score >= 70:
        tier = "✅ Strong Candidate"
        tier_color = "#3B82F6"
        tier_recommendation = "Recommended for Interview. Review minor missing skills."
    elif overall_score >= 50:
        tier = "⚠️ Moderate Match"
        tier_color = "#F59E0B"
        tier_recommendation = "Candidate fits foundational requirements but lacks key domain skills."
    else:
        tier = "❌ Low Compatibility"
        tier_color = "#EF4444"
        tier_recommendation = "Significant gaps in core requirements and technical competencies."

    return {
        "overall_score": overall_score,
        "semantic_score": round(semantic_score, 1),
        "skill_score": round(skill_match_ratio, 1),
        "ats_score": round(ats_score, 1),
        "experience_score": round(experience_score, 1),
        "tier": tier,
        "tier_color": tier_color,
        "tier_recommendation": tier_recommendation,
        "section_similarities": section_similarities,
        "ats_feedback": ats_eval["feedback"],
        "metrics_found": ats_eval["metrics_found_count"],
        "weights_used": weights
    }

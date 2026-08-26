import os
import json
from datetime import datetime
from typing import Dict, Any, List, Optional

from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Text, DateTime, ForeignKey, desc
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

Base = declarative_base()

class Candidate(Base):
    __tablename__ = 'candidates'

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(200), nullable=False)
    email = Column(String(200), nullable=True)
    phone = Column(String(100), nullable=True)
    linkedin = Column(String(300), nullable=True)
    github = Column(String(300), nullable=True)
    portfolio = Column(String(300), nullable=True)
    resume_filename = Column(String(300), nullable=True)
    raw_text = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    evaluations = relationship("Evaluation", back_populates="candidate", cascade="all, delete-orphan")


class JobDescription(Base):
    __tablename__ = 'job_descriptions'

    id = Column(Integer, primary_key=True, autoincrement=True)
    title = Column(String(200), nullable=False)
    company = Column(String(200), default="Enterprise Inc.")
    department = Column(String(200), default="Engineering")
    raw_text = Column(Text, nullable=False)
    required_skills = Column(Text, nullable=True)  # JSON string
    created_at = Column(DateTime, default=datetime.utcnow)

    evaluations = relationship("Evaluation", back_populates="job_description", cascade="all, delete-orphan")


class Evaluation(Base):
    __tablename__ = 'evaluations'

    id = Column(Integer, primary_key=True, autoincrement=True)
    candidate_id = Column(Integer, ForeignKey('candidates.id'), nullable=False)
    jd_id = Column(Integer, ForeignKey('job_descriptions.id'), nullable=False)
    
    overall_score = Column(Float, nullable=False)
    semantic_score = Column(Float, nullable=False)
    skill_score = Column(Float, nullable=False)
    ats_score = Column(Float, nullable=False)
    experience_score = Column(Float, nullable=False)
    tier = Column(String(100), nullable=False)
    
    matched_skills = Column(Text, nullable=True)  # JSON string
    missing_skills = Column(Text, nullable=True)  # JSON string
    section_scores = Column(Text, nullable=True)  # JSON string
    agent_feedback = Column(Text, nullable=True)  # JSON string
    created_at = Column(DateTime, default=datetime.utcnow)

    candidate = relationship("Candidate", back_populates="evaluations")
    job_description = relationship("JobDescription", back_populates="evaluations")


class DatabaseManager:
    """Database helper class managing SQLite storage and analytics queries."""

    def __init__(self, db_path: str = "resume_matcher.db"):
        self.db_path = db_path
        self.engine = create_engine(f"sqlite:///{db_path}", echo=False)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def save_evaluation(
        self,
        candidate_data: Dict[str, Any],
        jd_data: Dict[str, Any],
        score_data: Dict[str, Any],
        skill_comparison: Dict[str, Any],
        agent_eval: Dict[str, Any]
    ) -> int:
        """Save candidate, job description, and evaluation record."""
        session = self.Session()
        try:
            # 1. Create or retrieve candidate
            contacts = candidate_data.get("contacts", {})
            candidate = Candidate(
                name=candidate_data.get("name", "Candidate"),
                email=contacts.get("email"),
                phone=contacts.get("phone"),
                linkedin=contacts.get("linkedin"),
                github=contacts.get("github"),
                portfolio=contacts.get("portfolio"),
                resume_filename=candidate_data.get("filename", "resume.pdf"),
                raw_text=candidate_data.get("raw_text", "")
            )
            session.add(candidate)
            session.flush()

            # 2. Create Job Description
            jd = JobDescription(
                title=jd_data.get("title", "Software Engineering Role"),
                company=jd_data.get("company", "Tech Company"),
                department=jd_data.get("department", "Engineering"),
                raw_text=jd_data.get("raw_text", ""),
                required_skills=json.dumps(jd_data.get("skills", []))
            )
            session.add(jd)
            session.flush()

            # 3. Create Evaluation
            eval_record = Evaluation(
                candidate_id=candidate.id,
                jd_id=jd.id,
                overall_score=score_data.get("overall_score", 0.0),
                semantic_score=score_data.get("semantic_score", 0.0),
                skill_score=score_data.get("skill_score", 0.0),
                ats_score=score_data.get("ats_score", 0.0),
                experience_score=score_data.get("experience_score", 0.0),
                tier=score_data.get("tier", "Evaluated"),
                matched_skills=json.dumps(skill_comparison.get("matched_skills", [])),
                missing_skills=json.dumps(skill_comparison.get("missing_skills", [])),
                section_scores=json.dumps(score_data.get("section_similarities", {})),
                agent_feedback=json.dumps(agent_eval)
            )
            session.add(eval_record)
            session.commit()
            return eval_record.id
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def get_all_evaluations(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieve recent evaluation records."""
        session = self.Session()
        try:
            results = (
                session.query(Evaluation, Candidate, JobDescription)
                .join(Candidate, Evaluation.candidate_id == Candidate.id)
                .join(JobDescription, Evaluation.jd_id == JobDescription.id)
                .order_by(desc(Evaluation.created_at))
                .limit(limit)
                .all()
            )
            data = []
            for ev, cand, jd in results:
                data.append({
                    "id": ev.id,
                    "candidate_name": cand.name,
                    "candidate_email": cand.email,
                    "candidate_filename": cand.resume_filename,
                    "job_title": jd.title,
                    "company": jd.company,
                    "overall_score": ev.overall_score,
                    "semantic_score": ev.semantic_score,
                    "skill_score": ev.skill_score,
                    "ats_score": ev.ats_score,
                    "tier": ev.tier,
                    "matched_skills": json.loads(ev.matched_skills or "[]"),
                    "missing_skills": json.loads(ev.missing_skills or "[]"),
                    "agent_feedback": json.loads(ev.agent_feedback or "{}"),
                    "created_at": ev.created_at.strftime("%Y-%m-%d %H:%M")
                })
            return data
        finally:
            session.close()

    def get_leaderboard(self, jd_id: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieve top ranked candidates."""
        session = self.Session()
        try:
            query = (
                session.query(Evaluation, Candidate, JobDescription)
                .join(Candidate, Evaluation.candidate_id == Candidate.id)
                .join(JobDescription, Evaluation.jd_id == JobDescription.id)
            )
            if jd_id:
                query = query.filter(Evaluation.jd_id == jd_id)

            results = query.order_by(desc(Evaluation.overall_score)).all()
            data = []
            for ev, cand, jd in results:
                data.append({
                    "rank": len(data) + 1,
                    "candidate_name": cand.name,
                    "job_title": jd.title,
                    "overall_score": f"{ev.overall_score}%",
                    "semantic_score": f"{ev.semantic_score}%",
                    "skill_score": f"{ev.skill_score}%",
                    "ats_score": f"{ev.ats_score}%",
                    "tier": ev.tier,
                    "email": cand.email or "N/A",
                    "date": ev.created_at.strftime("%Y-%m-%d")
                })
            return data
        finally:
            session.close()

    def get_aggregate_stats(self) -> Dict[str, Any]:
        """Compute system-wide recruitment KPIs and analytics."""
        session = self.Session()
        try:
            evals = session.query(Evaluation).all()
            if not evals:
                return {
                    "total_screened": 0,
                    "avg_score": 0.0,
                    "top_tier_count": 0,
                    "top_missing_skills": []
                }

            total_screened = len(evals)
            avg_score = round(sum(e.overall_score for e in evals) / total_screened, 1)
            top_tier = sum(1 for e in evals if e.overall_score >= 85)

            # Skill frequency counts
            missing_freq = {}
            for e in evals:
                skills = json.loads(e.missing_skills or "[]")
                for s in skills:
                    missing_freq[s] = missing_freq.get(s, 0) + 1

            top_missing = sorted(missing_freq.items(), key=lambda x: x[1], reverse=True)[:10]

            return {
                "total_screened": total_screened,
                "avg_score": avg_score,
                "top_tier_count": top_tier,
                "top_missing_skills": top_missing
            }
        finally:
            session.close()

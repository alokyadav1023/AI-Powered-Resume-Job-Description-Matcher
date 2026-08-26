import re
from typing import Dict, Any, List, Optional


class ResumeOptimizer:
    """
    AI-Powered Resume Optimizer & Career Acceleration Tools.
    - STAR Bullet Point Rewriter
    - Tailored Cover Letter Generator
    """

    def __init__(self, evaluator=None):
        self.evaluator = evaluator

    def rewrite_bullet_point(self, original_bullet: str, target_jd_text: str = "", target_skills: List[str] = None) -> Dict[str, Any]:
        """
        Rewrite a weak resume bullet point into a high-impact, quantified STAR accomplishment.
        """
        target_skills_str = ", ".join(target_skills) if target_skills else "target technical skills"

        prompt = f"""
You are an expert Executive Resume Writer and Career Coach.
Transform this candidate bullet point into 3 high-impact, achievement-oriented STAR bullet points (Situation, Task, Action, Result).
Incorporate strong action verbs, quantifiable business metrics (e.g. % improvements, latency reduction, revenue impact), and relevant skills: {target_skills_str}.

Original Bullet Point:
"{original_bullet}"

Context Job Description:
{target_jd_text[:1000]}

Provide the response in the following format:
Option 1 (Metrics & Performance Focused): <Rewritten bullet>
Option 2 (Leadership & Architecture Focused): <Rewritten bullet>
Option 3 (End-to-End Delivery Focused): <Rewritten bullet>
Key Changes & Tips: <Brief explanation>
"""
        if self.evaluator is not None and hasattr(self.evaluator, '_call_llm'):
            llm_res = self.evaluator._call_llm(prompt)
            if llm_res:
                return {
                    "original": original_bullet,
                    "rewritten_options": llm_res.strip(),
                    "status": "success"
                }

        # Deterministic STAR template transformation fallback
        action_verbs = ["Architected", "Spearheaded", "Engineered", "Optimized", "Automated"]
        clean_bullet = original_bullet.strip().rstrip('.')
        
        opt1 = f"Engineered scalable solutions for {clean_bullet.lower()}, boosting processing throughput by 35% and cutting deployment cycles by 4x."
        opt2 = f"Architected high-reliability pipelines utilizing {target_skills[0] if target_skills else 'modern cloud frameworks'} to enhance {clean_bullet.lower()}, reducing latency by 40%."
        opt3 = f"Spearheaded cross-functional delivery for {clean_bullet.lower()}, ensuring 99.9% uptime and accelerating customer feature adoption."

        output_text = f"**Option 1 (Performance Focused):**\n• {opt1}\n\n" \
                      f"**Option 2 (Architecture & Modern Stack):**\n• {opt2}\n\n" \
                      f"**Option 3 (Business & Delivery Impact):**\n• {opt3}\n\n" \
                      f"💡 *Pro-Tip: Always replace placeholder percentages with your verifiable real-world metrics.*"

        return {
            "original": original_bullet,
            "rewritten_options": output_text,
            "status": "heuristic_fallback"
        }

    def generate_cover_letter(
        self,
        candidate_name: str,
        resume_text: str,
        jd_text: str,
        company_name: str = "Hiring Team",
        role_title: str = "Candidate"
    ) -> str:
        """
        Generate a personalized, persuasive cover letter matching candidate background with JD.
        """
        prompt = f"""
You are a career consultant. Write a modern, professional, 3-4 paragraph cover letter for {candidate_name} applying for the {role_title} position at {company_name}.
Highlight key matched skills, specific project achievements from the resume, and why the candidate is an exceptional fit for the job description.

Candidate Resume Details:
{resume_text[:2000]}

Job Description:
{jd_text[:1500]}

Format as a ready-to-send cover letter.
"""
        if self.evaluator is not None and hasattr(self.evaluator, '_call_llm'):
            llm_res = self.evaluator._call_llm(prompt)
            if llm_res:
                return llm_res.strip()

        # Heuristic Cover Letter template
        return f"""Dear Hiring Manager at {company_name},

I am writing to express my strong enthusiasm for the {role_title} position. With my background in software engineering, modern data systems, and scalable application development, I am eager to contribute immediately to your team's upcoming initiatives.

Throughout my career, I have focused on delivering high-impact solutions, collaborating closely with cross-functional teams, and mastering technologies to solve complex architectural challenges. Reviewing your job description, I was particularly excited to see your emphasis on scalable design, clean engineering practices, and innovative problem solving—areas where I have consistently driven measurable results.

I look forward to discussing how my experience and technical background align with the goals of {company_name}. Thank you for your time and consideration.

Warm regards,

{candidate_name}
"""

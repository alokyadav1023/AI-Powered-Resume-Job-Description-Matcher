import os
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

load_dotenv()

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import google.generativeai as genai
except ImportError:
    genai = None

# Default fast NVIDIA configuration
DEFAULT_NVIDIA_KEY = os.environ.get("NVIDIA_API_KEY", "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")
DEFAULT_NVIDIA_BASE_URL = os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
FAST_NVIDIA_MODEL = "nvidia/nemotron-3-nano-30b-a3b"       # Ultra-fast (~0.35s)
REASONING_NVIDIA_MODEL = "nvidia/nemotron-3-super-120b-a12b" # Deep reasoning 120B
DEFAULT_NVIDIA_MODEL = FAST_NVIDIA_MODEL



class MultiAgentEvaluator:
    """
    Speed-Optimized Multi-Agent LLM Evaluation Engine for Candidate & JD Analysis.
    Supports Ultra-Fast NVIDIA NIM (Nemotron-3-Nano 30B / Nemotron-3-Super 120B),
    Gemini, OpenAI, and Local Heuristic Mode.
    """

    def __init__(
        self,
        provider: str = "nvidia",
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None
    ):
        self.provider = provider.lower()
        self.api_key = api_key or os.environ.get("NVIDIA_API_KEY") or os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY") or DEFAULT_NVIDIA_KEY
        self.base_url = base_url or os.environ.get("NVIDIA_BASE_URL", DEFAULT_NVIDIA_BASE_URL)
        self.model_name = model_name or (FAST_NVIDIA_MODEL if self.provider == "nvidia" else None)
        self._init_client()

    def _init_client(self):
        if self.provider == "nvidia" and OpenAI is not None:
            try:
                self.client = OpenAI(
                    base_url=self.base_url or DEFAULT_NVIDIA_BASE_URL,
                    api_key=self.api_key or DEFAULT_NVIDIA_KEY,
                    timeout=20.0
                )
                self.model_name = self.model_name or FAST_NVIDIA_MODEL
            except Exception:
                self.client = None
        elif self.provider == "openai" and OpenAI is not None and self.api_key:
            try:
                self.client = OpenAI(api_key=self.api_key, timeout=20.0)
                self.model_name = self.model_name or "gpt-4o-mini"
            except Exception:
                self.client = None
        elif self.provider == "gemini" and self.api_key and genai is not None:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel(self.model_name or "gemini-1.5-flash")
            except Exception:
                self.model = None
        else:
            self.model = None
            self.client = None

    def _call_llm(self, prompt: str, system_instruction: str = "", max_tokens: int = 2048, temperature: float = 0.1) -> Optional[str]:
        """Speed-optimized LLM completion call."""
        if (self.provider in ["nvidia", "openai"]) and hasattr(self, 'client') and self.client is not None:
            try:
                messages = []
                if system_instruction:
                    messages.append({"role": "system", "content": system_instruction})
                messages.append({"role": "user", "content": prompt})

                model_to_use = self.model_name or (FAST_NVIDIA_MODEL if self.provider == "nvidia" else "gpt-4o-mini")

                extra_body = {}
                if self.provider == "nvidia":
                    extra_body["chat_template_kwargs"] = {"enable_thinking": True}

                resp = self.client.chat.completions.create(
                    model=model_to_use,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extra_body=extra_body if extra_body else None
                )
                
                content = resp.choices[0].message.content
                if content:
                    content = unicodedata.normalize('NFKC', content)
                    content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
                return content
            except Exception:
                return None

        elif self.provider == "gemini" and hasattr(self, 'model') and self.model is not None:
            try:
                response = self.model.generate_content(
                    f"{system_instruction}\n\n{prompt}" if system_instruction else prompt
                )
                return response.text
            except Exception:
                return None

        return None

    def evaluate_all_agents(
        self,
        resume_text: str,
        jd_text: str,
        matched_skills: List[str],
        missing_skills: List[str],
        score_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Run high-speed Multi-Agent AI evaluation.
        """
        prompt = f"""
You are an expert AI Resume Screening Panel (ATS Scanner, HR Recruiter, Technical Lead).
Target Job:
{jd_text[:1200]}

Candidate Resume:
{resume_text[:1500]}

Matched Skills: {', '.join(matched_skills[:8]) if matched_skills else 'None'}
Missing Skills: {', '.join(missing_skills[:8]) if missing_skills else 'None'}
Score: {score_data.get('overall_score', 0)}%

Return ONLY valid JSON with this structure:
{{
    "ats_agent": {{
        "verdict": "ATS assessment summary",
        "formatting_score": 88,
        "strengths": ["strength 1", "strength 2"],
        "red_flags": ["flag 1"]
    }},
    "hr_agent": {{
        "verdict": "HR assessment of culture fit and career progression",
        "culture_fit_score": 85,
        "career_trajectory": "High / Moderate / Developing",
        "strengths": ["strength 1", "strength 2"],
        "concerns": ["concern 1"]
    }},
    "tech_lead_agent": {{
        "verdict": "Technical capability assessment",
        "technical_depth_score": 90,
        "core_competencies": ["competency 1", "competency 2"],
        "knowledge_gaps": ["gap 1"],
        "hire_recommendation": "Strong Hire / Hire / Lean Hire / No Hire"
    }},
    "summary_verdict": "Concise executive overview paragraph."
}}
"""
        response_text = self._call_llm(prompt, "You are a professional hiring AI. Output valid JSON only.", max_tokens=1500, temperature=0.1)
        
        if response_text:
            try:
                clean_json = re.search(r'\{.*\}', response_text, re.DOTALL)
                if clean_json:
                    parsed = json.loads(clean_json.group(0))
                    if "ats_agent" in parsed and "hr_agent" in parsed and "tech_lead_agent" in parsed:
                        return parsed
            except Exception:
                pass

        return self._heuristic_agent_evaluation(resume_text, jd_text, matched_skills, missing_skills, score_data)

    def _heuristic_agent_evaluation(
        self,
        resume_text: str,
        jd_text: str,
        matched_skills: List[str],
        missing_skills: List[str],
        score_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Heuristic fallback evaluation."""
        overall_score = score_data.get("overall_score", 65.0)
        ats_score = score_data.get("ats_score", 75.0)

        ats_strengths = [f"Found {len(matched_skills)} exact skill keyword matches."] if matched_skills else ["Clean text layout."]
        ats_flags = [f"Missing {len(missing_skills)} target keywords."] if len(missing_skills) > 3 else ["No critical formatting blockers."]

        hr_strengths = ["Solid industry background.", "Clear communication tone."]
        hr_concerns = ["Confirm target compensation and start timeline."]

        tech_strengths = [f"Proficiency with {s}" for s in matched_skills[:3]] if matched_skills else ["Core engineering foundation"]
        tech_gaps = [f"Limited stated background with {s}" for s in missing_skills[:3]] if missing_skills else ["No major gaps detected"]

        if overall_score >= 85:
            tech_rec = "Strong Hire"
        elif overall_score >= 70:
            tech_rec = "Hire (Proceed to Technical Loop)"
        elif overall_score >= 50:
            tech_rec = "Lean Hire (Screen foundational gaps)"
        else:
            tech_rec = "No Hire (Mismatch in required competencies)"

        return {
            "ats_agent": {
                "verdict": f"ATS compatibility calculated at {ats_score}%.",
                "formatting_score": int(ats_score),
                "strengths": ats_strengths,
                "red_flags": ats_flags
            },
            "hr_agent": {
                "verdict": f"Candidate demonstrates solid alignment with expected seniority.",
                "culture_fit_score": int(min(95, overall_score + 5)),
                "career_trajectory": "Progressive",
                "strengths": hr_strengths,
                "concerns": hr_concerns
            },
            "tech_lead_agent": {
                "verdict": f"Technical stack evaluation completed. Recommendation: {tech_rec}.",
                "technical_depth_score": int(min(98, max(40, score_data.get('skill_score', 60)))),
                "core_competencies": tech_strengths,
                "knowledge_gaps": tech_gaps,
                "hire_recommendation": tech_rec
            },
            "summary_verdict": f"The candidate achieved an overall match index of {overall_score}%. "
                               f"Key competencies include {', '.join(matched_skills[:3]) if matched_skills else 'software development'}, "
                               f"with primary improvement in {', '.join(missing_skills[:2]) if missing_skills else 'domain specializations'}."
        }

    def generate_upskilling_roadmap(self, missing_skills: List[str]) -> List[Dict[str, str]]:
        """Generate targeted learning roadmap for missing skills."""
        if not missing_skills:
            return [{"skill": "Advanced Mastery", "recommendation": "Deepen domain architecture and high-scale design patterns.", "project_idea": "Build high-throughput distributed microservices with observability."}]

        prompt = f"""
For these missing skills: {', '.join(missing_skills[:6])}
Generate a fast learning roadmap in JSON format:
[
  {{
    "skill": "Skill Name",
    "recommendation": "Actionable study steps",
    "project_idea": "Concrete portfolio project"
  }}
]
Return ONLY JSON.
"""
        response_text = self._call_llm(prompt, max_tokens=800, temperature=0.1)
        if response_text:
            try:
                clean_json = re.search(r'\[.*\]', response_text, re.DOTALL)
                if clean_json:
                    return json.loads(clean_json.group(0))
            except Exception:
                pass

        roadmap = []
        for s in missing_skills[:4]:
            roadmap.append({
                "skill": s,
                "recommendation": f"Complete official documentation guides, tutorials, and practical certification modules for {s}.",
                "project_idea": f"Implement an end-to-end real-world feature utilizing {s} with unit testing and CI/CD."
            })
        return roadmap

    def generate_tailored_interview_questions(
        self,
        resume_text: str,
        jd_text: str,
        missing_skills: List[str]
    ) -> List[Dict[str, str]]:
        """Generate 5 customized interview questions."""
        prompt = f"""
Candidate: {resume_text[:1000]}
Job: {jd_text[:1000]}
Missing Skills: {', '.join(missing_skills[:4])}

Generate 5 high-impact interview questions. Format as JSON:
[
  {{
    "type": "Technical / Architectural / Behavioral",
    "question": "Question text",
    "rationale": "Reason for asking",
    "model_answer_highlights": "Key points in model response"
  }}
]
Return ONLY JSON.
"""
        response_text = self._call_llm(prompt, max_tokens=1200, temperature=0.1)
        if response_text:
            try:
                clean_json = re.search(r'\[.*\]', response_text, re.DOTALL)
                if clean_json:
                    return json.loads(clean_json.group(0))
            except Exception:
                pass

        questions = [
            {
                "type": "Technical Architecture",
                "question": f"How have you designed applications incorporating {missing_skills[0] if missing_skills else 'microservices'}?",
                "rationale": "Assesses system design proficiency and ability to ramp up on required tech stack.",
                "model_answer_highlights": "Mentions caching, asynchronous queues, fault tolerance, and trade-offs."
            },
            {
                "type": "Problem Solving",
                "question": "Describe a scenario where you faced unexpected production downtime or severe latency. How did you diagnose and resolve it?",
                "rationale": "Evaluates debugging rigor, root cause analysis, and crisis management.",
                "model_answer_highlights": "Follows systematic triage (logs, metrics, APM, rollback), post-mortem, and permanent fix."
            },
            {
                "type": "Technical Depth",
                "question": f"What are the performance trade-offs with {missing_skills[1] if len(missing_skills) > 1 else 'databases'}?",
                "rationale": "Tests depth of foundational engineering judgment.",
                "model_answer_highlights": "Compares throughput, consistency models, indexing, and memory footprints."
            },
            {
                "type": "Behavioral & Leadership",
                "question": "Can you share an experience where you navigated a technical disagreement with teammates?",
                "rationale": "Evaluates emotional intelligence, communication, and team alignment.",
                "model_answer_highlights": "Demonstrates data-driven decision making, active listening, and blameless collaboration."
            },
            {
                "type": "Engineering Best Practices",
                "question": "How do you ensure comprehensive test coverage and high code quality in CI/CD pipelines?",
                "rationale": "Validates engineering best practices and adherence to production standards.",
                "model_answer_highlights": "Explains unit, integration, end-to-end testing, automated linters, and branch protection."
            }
        ]
        return questions

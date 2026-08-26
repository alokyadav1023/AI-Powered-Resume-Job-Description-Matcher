import os
import io
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from core.parser import parse_resume, extract_text, extract_candidate_name, segment_resume_sections
from core.nlp_engine import extract_skills, compare_skills, SKILL_TAXONOMY
from core.embeddings import get_embedding_engine
from core.scoring import calculate_compatibility_score, calculate_ats_quality_score
from core.agents import MultiAgentEvaluator, DEFAULT_NVIDIA_KEY, DEFAULT_NVIDIA_BASE_URL, DEFAULT_NVIDIA_MODEL
from core.rag_engine import RAGEngine
from core.optimizer import ResumeOptimizer
from core.database import DatabaseManager

# Page Configuration
st.set_page_config(
    page_title="AI Resume & Job Matcher - NVIDIA NIM Powered",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Custom CSS
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), "styles", "custom.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# Initialize Database
@st.cache_resource
def get_db():
    return DatabaseManager("resume_matcher.db")

db = get_db()

# Initialize Session State Variables
if "eval_result" not in st.session_state:
    st.session_state.eval_result = None
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "batch_results" not in st.session_state:
    st.session_state.batch_results = None

# Sample Data Directory Loader
SAMPLE_RESUME_DIR = os.path.join(os.path.dirname(__file__), "sample_data", "sample_resumes")
SAMPLE_JD_DIR = os.path.join(os.path.dirname(__file__), "sample_data", "sample_jds")

def load_sample_file(folder: str, filename: str) -> str:
    path = os.path.join(folder, filename)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return ""

# Sidebar Configuration
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=64)
    st.title("AI Matcher Hub")
    st.caption("⚡ Powered by NVIDIA NIM & LLMs")
    
    st.divider()
    
    st.subheader("⚙️ Model & AI Settings")
    ai_provider = st.selectbox(
        "LLM Provider",
        ["⚡ NVIDIA NIM (Ultra-Fast 30B)", "🧠 NVIDIA NIM (Nemotron 120B Super)", "Google Gemini", "OpenAI", "Local / Heuristic AI"],
        index=0
    )
    
    api_key = ""
    custom_model = None
    
    if "NVIDIA" in ai_provider:
        api_key = st.text_input(
            "NVIDIA API Key",
            value=DEFAULT_NVIDIA_KEY,
            type="password",
            help="NVIDIA NIM API Key pre-configured and ready."
        )
        if "Ultra-Fast" in ai_provider:
            custom_model = "nvidia/nemotron-3-nano-30b-a3b"
            st.success("⚡ Ultra-Fast Mode: ~0.35s Latency")
        else:
            custom_model = "nvidia/nemotron-3-super-120b-a12b"
            st.success("🧠 Deep Reasoning Mode: 120B Nemotron")
    elif ai_provider == "Google Gemini":
        api_key = st.text_input("Gemini API Key", type="password", help="Enter Google AI Studio API Key")
        custom_model = "gemini-1.5-flash"
    elif ai_provider == "OpenAI":
        api_key = st.text_input("OpenAI API Key", type="password", help="Enter OpenAI API Key")
        custom_model = "gpt-4o-mini"

    provider_map = {
        "⚡ NVIDIA NIM (Ultra-Fast 30B)": "nvidia",
        "🧠 NVIDIA NIM (Nemotron 120B Super)": "nvidia",
        "Google Gemini": "gemini",
        "OpenAI": "openai",
        "Local / Heuristic AI": "heuristic"
    }

    evaluator = MultiAgentEvaluator(
        provider=provider_map.get(ai_provider, "nvidia"),
        api_key=api_key if api_key else None,
        model_name=custom_model
    )
    optimizer = ResumeOptimizer(evaluator=evaluator)

    st.divider()
    
    st.subheader("⚖️ Scoring Weights")
    with st.expander("Customize Metric Weights", expanded=False):
        w_semantic = st.slider("Semantic Similarity %", 10, 60, 40, step=5) / 100.0
        w_hard_skills = st.slider("Hard Skills %", 10, 60, 30, step=5) / 100.0
        w_soft_skills = st.slider("Soft Skills %", 0, 30, 10, step=5) / 100.0
        w_exp = st.slider("Experience %", 0, 30, 10, step=5) / 100.0
        w_ats = st.slider("ATS Quality %", 0, 30, 10, step=5) / 100.0
        
        total_w = w_semantic + w_hard_skills + w_soft_skills + w_exp + w_ats
        if round(total_w, 2) != 1.0:
            st.caption(f"⚠️ Total weight is {int(round(total_w*100))}%. Will be normalized.")

    custom_weights = {
        "semantic": w_semantic / total_w,
        "hard_skills": w_hard_skills / total_w,
        "soft_skills": w_soft_skills / total_w,
        "experience": w_exp / total_w,
        "ats_quality": w_ats / total_w
    }

    st.divider()
    st.info("💡 **Quick Tip**: Try 1-Click Sample Profiles in the Single Match tab to test instantly!")

# Top Header
st.markdown("""
<div class="main-header">
    <h1>🎯 AI-Powered Resume & Job Description Matcher</h1>
    <p>Enterprise screening, semantic embedding vector matching, multi-agent AI evaluation with NVIDIA NIM Nemotron-120B, and RAG knowledge search.</p>
</div>
""", unsafe_allow_html=True)

# Main Tabs Navigation
tabs = st.tabs([
    "🎯 Single Candidate Match",
    "👥 Batch Screening Leaderboard",
    "💬 RAG AI Assistant",
    "✍️ Resume Optimizer (STAR)",
    "📊 SQL Analytics Dashboard"
])

# ==============================================================================
# TAB 1: SINGLE CANDIDATE MATCH & DEEP DIVE
# ==============================================================================
with tabs[0]:
    st.subheader("📄 Upload Resume & Target Job Description")
    
    col_res, col_jd = st.columns(2)
    
    with col_res:
        st.markdown("##### 1. Candidate Resume")
        sample_resumes = ["-- Upload Custom Resume --", "Alex Morgan (Senior AI / ML Engineer)", "Priya Sharma (Senior Full Stack Engineer)", "Marcus Chen (Senior Data Analyst)"]
        selected_res_sample = st.selectbox("Or choose a pre-loaded sample resume:", sample_resumes, index=1)
        
        uploaded_resume = st.file_uploader("Upload Resume (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"])
        
        resume_raw_text = ""
        resume_name = "Candidate Resume"
        
        if uploaded_resume is not None:
            resume_raw_text = extract_text(uploaded_resume, uploaded_resume.name)
            resume_name = uploaded_resume.name
        elif selected_res_sample == "Alex Morgan (Senior AI / ML Engineer)":
            resume_raw_text = load_sample_file(SAMPLE_RESUME_DIR, "Senior_AI_ML_Engineer_Resume.txt")
            resume_name = "Alex_Morgan_AI_Resume.txt"
        elif selected_res_sample == "Priya Sharma (Senior Full Stack Engineer)":
            resume_raw_text = load_sample_file(SAMPLE_RESUME_DIR, "FullStack_Software_Engineer_Resume.txt")
            resume_name = "Priya_Sharma_FullStack_Resume.txt"
        elif selected_res_sample == "Marcus Chen (Senior Data Analyst)":
            resume_raw_text = load_sample_file(SAMPLE_RESUME_DIR, "Data_Analyst_Resume.txt")
            resume_name = "Marcus_Chen_DataAnalyst_Resume.txt"

        if resume_raw_text:
            with st.expander("👁️ Preview Extracted Resume Text", expanded=False):
                st.text_area("Resume Text", resume_raw_text, height=200, disabled=True)

    with col_jd:
        st.markdown("##### 2. Target Job Description")
        sample_jds = ["-- Paste Custom JD --", "Nexus AI Labs - Senior AI / RAG Engineer", "CloudScale Tech - Senior Full Stack Engineer", "FinCorp Global - Lead Data Analyst"]
        selected_jd_sample = st.selectbox("Or choose a sample job description:", sample_jds, index=1)
        
        jd_input_text = ""
        jd_title = "Target Job Role"
        
        if selected_jd_sample == "Nexus AI Labs - Senior AI / RAG Engineer":
            jd_input_text = load_sample_file(SAMPLE_JD_DIR, "AI_RAG_Engineer_JD.txt")
            jd_title = "Senior AI / RAG Systems Engineer"
        elif selected_jd_sample == "CloudScale Tech - Senior Full Stack Engineer":
            jd_input_text = load_sample_file(SAMPLE_JD_DIR, "Senior_FullStack_Engineer_JD.txt")
            jd_title = "Senior Full Stack Engineer"
        elif selected_jd_sample == "FinCorp Global - Lead Data Analyst":
            jd_input_text = load_sample_file(SAMPLE_JD_DIR, "Data_Analytics_Lead_JD.txt")
            jd_title = "Lead Data Analyst & BI Specialist"

        jd_text = st.text_area("Job Description Text", value=jd_input_text, height=200, placeholder="Paste job description requirements and responsibilities here...")

    st.write("")
    run_match_btn = st.button("🚀 Run AI Deep Screening & Matching", type="primary", use_container_width=True)

    if run_match_btn:
        if not resume_raw_text or not jd_text:
            st.error("Please provide both a Candidate Resume and a Job Description to evaluate.")
        else:
            with st.spinner("🧠 Running NLP parsing, dense embeddings, and Multi-Agent NVIDIA NIM evaluation..."):
                parsed_resume = parse_resume(resume_raw_text.encode('utf-8'), resume_name)
                res_skills_data = extract_skills(parsed_resume["raw_text"])
                jd_skills_data = extract_skills(jd_text)
                skill_comp = compare_skills(res_skills_data["all_skills"], jd_skills_data["all_skills"])

                emb_engine = get_embedding_engine()
                section_sims = emb_engine.compute_section_similarities(parsed_resume["sections"], jd_text)

                score_data = calculate_compatibility_score(
                    parsed_resume, jd_text, skill_comp, section_sims, weights=custom_weights
                )

                agent_eval = evaluator.evaluate_all_agents(
                    parsed_resume["raw_text"], jd_text,
                    skill_comp["matched_skills"], skill_comp["missing_skills"],
                    score_data
                )

                roadmap = evaluator.generate_upskilling_roadmap(skill_comp["missing_skills"])
                interview_qs = evaluator.generate_tailored_interview_questions(
                    parsed_resume["raw_text"], jd_text, skill_comp["missing_skills"]
                )

                rag = RAGEngine(parsed_resume["raw_text"], jd_text, parsed_resume["name"])
                st.session_state.rag_engine = rag

                st.session_state.eval_result = {
                    "parsed_resume": parsed_resume,
                    "jd_text": jd_text,
                    "jd_title": jd_title,
                    "res_skills_data": res_skills_data,
                    "jd_skills_data": jd_skills_data,
                    "skill_comp": skill_comp,
                    "score_data": score_data,
                    "agent_eval": agent_eval,
                    "roadmap": roadmap,
                    "interview_qs": interview_qs
                }

    if st.session_state.eval_result is not None:
        res = st.session_state.eval_result
        score = res["score_data"]
        cand = res["parsed_resume"]
        skill_comp = res["skill_comp"]
        agents = res["agent_eval"]

        st.divider()
        st.markdown(f"### 📋 Screening Evaluation Report: **{cand['name']}**")
        
        st.markdown(f"""
        <div class="tier-banner" style="background-color: rgba(16, 185, 129, 0.12); border: 2px solid {score['tier_color']}; color: {score['tier_color']};">
            {score['tier']} &nbsp;|&nbsp; {score['tier_recommendation']}
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-value" style="color: {score['tier_color']};">{score['overall_score']}%</div>
                <div class="kpi-label">Overall Match</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-value" style="color: #60A5FA;">{score['semantic_score']}%</div>
                <div class="kpi-label">Semantic Similarity</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-value" style="color: #34D399;">{score['skill_score']}%</div>
                <div class="kpi-label">Skill Match</div>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-value" style="color: #A78BFA;">{score['ats_score']}%</div>
                <div class="kpi-label">ATS Readiness</div>
            </div>
            """, unsafe_allow_html=True)
        with c5:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-value" style="color: #FBBF24;">{score['experience_score']}%</div>
                <div class="kpi-label">Experience Fit</div>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        v_col1, v_col2 = st.columns(2)
        with v_col1:
            st.markdown("##### 🕸️ Multi-Dimensional Competency Radar")
            categories = ['Semantic Fit', 'Hard Skills', 'Soft Skills', 'Experience Level', 'ATS Optimization']
            values = [
                score['semantic_score'],
                score['skill_score'],
                score['skill_score'],
                score['experience_score'],
                score['ats_score']
            ]
            
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill='toself',
                fillcolor='rgba(99, 102, 241, 0.25)',
                line=dict(color='#6366F1', width=2),
                name=cand['name']
            ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                showlegend=False,
                margin=dict(l=40, r=40, t=30, b=30),
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with v_col2:
            st.markdown("##### 📊 Section Semantic Similarity")
            sec_sims = score["section_similarities"]
            sec_df = pd.DataFrame({
                "Section": ["Overall", "Experience", "Skills", "Summary"],
                "Similarity Score (%)": [
                    sec_sims.get("overall", 0),
                    sec_sims.get("experience", 0),
                    sec_sims.get("skills", 0),
                    sec_sims.get("summary", 0)
                ]
            })
            fig_bar = px.bar(
                sec_df, x="Section", y="Similarity Score (%)",
                color="Similarity Score (%)",
                color_continuous_scale="Viridis",
                range_y=[0, 100],
                text_auto=True
            )
            fig_bar.update_layout(
                margin=dict(l=20, r=20, t=30, b=20),
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("### 🔍 Skill Comparison Matrix")
        sk_c1, sk_c2 = st.columns(2)
        
        with sk_c1:
            st.markdown(f"##### ✅ Matched Skills ({len(skill_comp['matched_skills'])})")
            if skill_comp["matched_skills"]:
                chips_html = " ".join([f"<span class='skill-chip chip-matched'>✓ {s}</span>" for s in skill_comp["matched_skills"]])
                st.markdown(chips_html, unsafe_allow_html=True)
            else:
                st.info("No exact matching skills found.")

        with sk_c2:
            st.markdown(f"##### ❌ Missing Skills from JD ({len(skill_comp['missing_skills'])})")
            if skill_comp["missing_skills"]:
                chips_html = " ".join([f"<span class='skill-chip chip-missing'>✗ {s}</span>" for s in skill_comp["missing_skills"]])
                st.markdown(chips_html, unsafe_allow_html=True)
            else:
                st.success("Candidate covers 100% of detected JD skills!")

        st.write("")
        with st.expander("➕ View Additional Candidate Skills (Not specifically requested in JD)", expanded=False):
            if skill_comp["extra_skills"]:
                chips_html = " ".join([f"<span class='skill-chip chip-extra'>+ {s}</span>" for s in skill_comp["extra_skills"]])
                st.markdown(chips_html, unsafe_allow_html=True)
            else:
                st.caption("None detected.")

        st.divider()

        st.markdown("### 🤖 Multi-Agent AI Assessment Panel")
        ag_c1, ag_c2, ag_c3 = st.columns(3)
        
        with ag_c1:
            ats_info = agents.get("ats_agent", {})
            st.markdown(f"""
            <div class="agent-card agent-ats">
                <div class="agent-title">📄 ATS Scanner Agent ({ats_info.get('formatting_score', 80)}/100)</div>
                <p><em>{ats_info.get('verdict', 'ATS parsed cleanly.')}</em></p>
                <strong>Strengths:</strong>
                <ul>{''.join([f"<li>{s}</li>" for s in ats_info.get('strengths', ['Standard formatting'])])}</ul>
                <strong>Flagged Items:</strong>
                <ul>{''.join([f"<li>{f}</li>" for f in ats_info.get('red_flags', ['None'])])}</ul>
            </div>
            """, unsafe_allow_html=True)

        with ag_c2:
            hr_info = agents.get("hr_agent", {})
            st.markdown(f"""
            <div class="agent-card agent-hr">
                <div class="agent-title">👔 HR Recruiter Agent ({hr_info.get('culture_fit_score', 80)}/100)</div>
                <p><em>{hr_info.get('verdict', 'Solid profile alignment.')}</em></p>
                <p><strong>Trajectory:</strong> {hr_info.get('career_trajectory', 'Progressive')}</p>
                <strong>Key Observations:</strong>
                <ul>{''.join([f"<li>{s}</li>" for s in hr_info.get('strengths', ['Clear experience'])])}</ul>
                <strong>Potential Concerns:</strong>
                <ul>{''.join([f"<li>{c}</li>" for c in hr_info.get('concerns', ['None'])])}</ul>
            </div>
            """, unsafe_allow_html=True)

        with ag_c3:
            tech_info = agents.get("tech_lead_agent", {})
            st.markdown(f"""
            <div class="agent-card agent-tech">
                <div class="agent-title">💻 Technical Lead Agent ({tech_info.get('technical_depth_score', 80)}/100)</div>
                <p><em>{tech_info.get('verdict', 'Strong technical competence.')}</em></p>
                <p><strong>Verdict:</strong> <b>{tech_info.get('hire_recommendation', 'Hire')}</b></p>
                <strong>Core Competencies:</strong>
                <ul>{''.join([f"<li>{c}</li>" for c in tech_info.get('core_competencies', ['Good baseline tech stack'])])}</ul>
                <strong>Knowledge Gaps:</strong>
                <ul>{''.join([f"<li>{g}</li>" for g in tech_info.get('knowledge_gaps', ['None'])])}</ul>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        u_col, q_col = st.columns(2)
        with u_col:
            st.markdown("### 🚀 Personalized Upskilling Roadmap")
            if res.get("roadmap"):
                for item in res["roadmap"]:
                    with st.container():
                        st.markdown(f"**🔹 {item.get('skill', 'Technology')}**")
                        st.markdown(f"• **Action Plan**: {item.get('recommendation', 'Study core concepts.')}")
                        st.markdown(f"• **Hands-on Project**: {item.get('project_idea', 'Build sample application.')}")
                        st.write("")
            else:
                st.success("No missing skills to upskill!")

        with q_col:
            st.markdown("### ❓ Tailored Technical & Behavioral Interview Questions")
            if res.get("interview_qs"):
                for idx, q in enumerate(res["interview_qs"], 1):
                    with st.expander(f"Q{idx} [{q.get('type', 'Technical')}]: {q.get('question')[:60]}..."):
                        st.markdown(f"**Question:** {q.get('question')}")
                        st.markdown(f"**Target Rationale:** *{q.get('rationale', '')}*")
                        st.markdown(f"**Top Candidate Highlights:** {q.get('model_answer_highlights', '')}")

        st.divider()
        
        save_col1, save_col2 = st.columns([3, 1])
        with save_col1:
            st.caption(f"Save this screening record to SQLite for historical candidate analytics and recruiter leaderboards.")
        with save_col2:
            if st.button("💾 Save to SQL Database", use_container_width=True):
                jd_dict = {
                    "title": res["jd_title"],
                    "company": "Nexus / CloudScale",
                    "department": "Engineering",
                    "raw_text": res["jd_text"],
                    "skills": res["jd_skills_data"]["all_skills"]
                }
                eval_id = db.save_evaluation(
                    cand, jd_dict, score, skill_comp, agents
                )
                st.success(f"✅ Record saved successfully! (Evaluation ID #{eval_id})")

# ==============================================================================
# TAB 2: BATCH SCREENING & RECRUITER LEADERBOARD
# ==============================================================================
with tabs[1]:
    st.subheader("👥 Batch Resume Screening & Candidate Ranking")
    st.caption("Upload multiple candidate resumes simultaneously to automatically screen, rank, and generate an executive leaderboard.")

    b_col1, b_col2 = st.columns([1, 1])
    with b_col1:
        batch_files = st.file_uploader(
            "Upload Multiple Resumes (PDF, DOCX, TXT)",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True
        )
        use_sample_batch = st.checkbox("Or test with all pre-loaded sample resumes (Alex Morgan, Priya Sharma, Marcus Chen)", value=True if not batch_files else False)
        
    with b_col2:
        batch_jd_sample = st.selectbox(
            "Select Target Job Description for Batch Screening:",
            ["Nexus AI Labs - Senior AI / RAG Engineer", "CloudScale Tech - Senior Full Stack Engineer", "FinCorp Global - Lead Data Analyst"]
        )
        if batch_jd_sample == "Nexus AI Labs - Senior AI / RAG Engineer":
            batch_jd_text = load_sample_file(SAMPLE_JD_DIR, "AI_RAG_Engineer_JD.txt")
            batch_jd_title = "Senior AI / RAG Systems Engineer"
        elif batch_jd_sample == "CloudScale Tech - Senior Full Stack Engineer":
            batch_jd_text = load_sample_file(SAMPLE_JD_DIR, "Senior_FullStack_Engineer_JD.txt")
            batch_jd_title = "Senior Full Stack Engineer"
        else:
            batch_jd_text = load_sample_file(SAMPLE_JD_DIR, "Data_Analytics_Lead_JD.txt")
            batch_jd_title = "Lead Data Analyst & BI Specialist"

    st.write("")
    run_batch_btn = st.button("⚡ Run Batch Screening & Rank Candidates", type="primary", use_container_width=True)

    if run_batch_btn:
        resumes_to_process = []
        if batch_files:
            for f in batch_files:
                text = extract_text(f, f.name)
                resumes_to_process.append((f.name, text))
        elif use_sample_batch:
            resumes_to_process = [
                ("Senior_AI_ML_Engineer_Resume.txt", load_sample_file(SAMPLE_RESUME_DIR, "Senior_AI_ML_Engineer_Resume.txt")),
                ("FullStack_Software_Engineer_Resume.txt", load_sample_file(SAMPLE_RESUME_DIR, "FullStack_Software_Engineer_Resume.txt")),
                ("Data_Analyst_Resume.txt", load_sample_file(SAMPLE_RESUME_DIR, "Data_Analyst_Resume.txt"))
            ]

        if not resumes_to_process:
            st.error("Please upload resumes or check 'use sample resumes'.")
        else:
            with st.spinner(f"Screening and ranking {len(resumes_to_process)} candidate resumes with NVIDIA NIM..."):
                emb_engine = get_embedding_engine()
                jd_skills_data = extract_skills(batch_jd_text)
                batch_rows = []

                for fname, raw_text in resumes_to_process:
                    parsed = parse_resume(raw_text.encode('utf-8'), fname)
                    res_skills = extract_skills(raw_text)
                    comp = compare_skills(res_skills["all_skills"], jd_skills_data["all_skills"])
                    sec_sims = emb_engine.compute_section_similarities(parsed["sections"], batch_jd_text)
                    score_res = calculate_compatibility_score(parsed, batch_jd_text, comp, sec_sims, weights=custom_weights)
                    
                    batch_rows.append({
                        "Candidate Name": parsed["name"],
                        "File Name": fname,
                        "Email": parsed["contacts"]["email"] or "N/A",
                        "Overall Score (%)": score_res["overall_score"],
                        "Semantic Score (%)": score_res["semantic_score"],
                        "Skill Match (%)": score_res["skill_score"],
                        "ATS Score (%)": score_res["ats_score"],
                        "Tier": score_res["tier"],
                        "Matched Skills Count": len(comp["matched_skills"]),
                        "Missing Skills Count": len(comp["missing_skills"]),
                        "raw_parsed": parsed,
                        "score_res": score_res,
                        "comp": comp
                    })

                batch_rows.sort(key=lambda x: x["Overall Score (%)"], reverse=True)
                for idx, row in enumerate(batch_rows, 1):
                    row["Rank"] = f"#{idx}"

                st.session_state.batch_results = batch_rows

    if st.session_state.batch_results:
        results = st.session_state.batch_results
        st.markdown(f"### 🏆 Recruiter Leaderboard: Target Role — *{batch_jd_title}*")
        
        df_leaderboard = pd.DataFrame([{
            "Rank": r["Rank"],
            "Candidate Name": r["Candidate Name"],
            "Overall Score": f"{r['Overall Score (%)']}%",
            "Semantic Fit": f"{r['Semantic Score (%)']}%",
            "Skill Match": f"{r['Skill Match (%)']}%",
            "ATS Score": f"{r['ATS Score (%)']}%",
            "Tier": r["Tier"],
            "Email": r["Email"]
        } for r in results])

        st.dataframe(df_leaderboard, use_container_width=True, hide_index=True)

        fig_batch = px.bar(
            pd.DataFrame(results),
            x="Candidate Name",
            y=["Overall Score (%)", "Semantic Score (%)", "Skill Match (%)", "ATS Score (%)"],
            barmode="group",
            title="Candidate Performance Comparison Across Screening Metrics"
        )
        fig_batch.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=350)
        st.plotly_chart(fig_batch, use_container_width=True)

        csv_data = df_leaderboard.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Leaderboard to CSV",
            data=csv_data,
            file_name="candidate_screening_leaderboard.csv",
            mime="text/csv"
        )

# ==============================================================================
# TAB 3: RAG AI ASSISTANT & ENTERPRISE SEARCH
# ==============================================================================
with tabs[2]:
    st.subheader("💬 RAG AI Assistant & Knowledge Search")
    st.caption("Ask contextual questions against the uploaded candidate resume and target job description with source snippet citations.")

    if st.session_state.rag_engine is None:
        st.info("ℹ️ Please run a screening evaluation in the **'Single Candidate Match'** tab first to index the resume and JD.")
    else:
        st.markdown("##### Quick Inquiries:")
        q_cols = st.columns(3)
        sample_q = ""
        with q_cols[0]:
            if st.button("🔎 Candidate technical achievements?", use_container_width=True):
                sample_q = "What are the candidate's biggest technical achievements?"
        with q_cols[1]:
            if st.button("⚠️ Missing critical JD skills?", use_container_width=True):
                sample_q = "What critical JD skills is the candidate missing?"
        with q_cols[2]:
            if st.button("🎓 Education & seniority summary", use_container_width=True):
                sample_q = "Summarize candidate education, degrees, and estimated years of experience."

        user_query = st.text_input("Ask any question about the candidate or job requirements:", value=sample_q, placeholder="e.g. Does the candidate have experience with Kubernetes or AWS in production?")
        
        if st.button("Ask Assistant", type="primary"):
            if user_query:
                with st.spinner("Searching document vector chunks and synthesizing answer via NVIDIA Nemotron..."):
                    ans_data = st.session_state.rag_engine.answer_query(user_query, evaluator=evaluator)
                    
                    st.markdown("### 💡 Assistant Answer:")
                    st.markdown(ans_data["answer"])
                    
                    st.markdown("##### 📌 Source Citations & Context Snippets:")
                    for idx, src in enumerate(ans_data["sources"], 1):
                        with st.expander(f"Source {idx}: [{src['source']}] — Similarity Match: {src['similarity']}%"):
                            st.write(f'"{src["text"]}"')

# ==============================================================================
# TAB 4: RESUME OPTIMIZER & STAR REWRITER
# ==============================================================================
with tabs[3]:
    st.subheader("✍️ AI Resume Optimizer & Career Tools")
    
    sub_opt_tabs = st.tabs(["⭐ STAR Bullet Point Rewriter", "✉️ AI Cover Letter Generator"])
    
    with sub_opt_tabs[0]:
        st.markdown("##### Transform Weak Resume Bullets into Quantified STAR Accomplishments")
        st.caption("Situation / Task, Action, and Measurable Result (STAR) optimization tailored to job requirements.")
        
        sample_bullet_input = st.text_area(
            "Enter an existing resume bullet point or draft achievement:",
            value="Worked on machine learning models and helped deploy them to AWS.",
            height=100
        )
        
        if st.button("✨ Rewrite with STAR Method", type="primary"):
            if sample_bullet_input:
                with st.spinner("Engineering high-impact action bullets with metrics..."):
                    target_skills = st.session_state.eval_result["skill_comp"]["missing_skills"] if st.session_state.eval_result else ["Python", "AWS", "Machine Learning"]
                    res_bullets = optimizer.rewrite_bullet_point(
                        sample_bullet_input,
                        target_jd_text=st.session_state.eval_result["jd_text"] if st.session_state.eval_result else "",
                        target_skills=target_skills
                    )
                    st.markdown("### 🚀 High-Impact STAR Variations:")
                    st.markdown(res_bullets["rewritten_options"])

    with sub_opt_tabs[1]:
        st.markdown("##### Generate Tailored Cover Letter")
        st.caption("Synthesize candidate resume strengths and job description into an executive cover letter.")
        
        cl_col1, cl_col2 = st.columns(2)
        with cl_col1:
            cl_cand_name = st.text_input("Candidate Name", value="Alex Morgan" if not st.session_state.eval_result else st.session_state.eval_result["parsed_resume"]["name"])
            cl_company = st.text_input("Target Company", value="Nexus AI Labs")
        with cl_col2:
            cl_role = st.text_input("Target Role Title", value="Senior AI Engineer")

        if st.button("📝 Generate Custom Cover Letter", type="primary"):
            with st.spinner("Drafting personalized cover letter..."):
                r_text = st.session_state.eval_result["parsed_resume"]["raw_text"] if st.session_state.eval_result else load_sample_file(SAMPLE_RESUME_DIR, "Senior_AI_ML_Engineer_Resume.txt")
                j_text = st.session_state.eval_result["jd_text"] if st.session_state.eval_result else load_sample_file(SAMPLE_JD_DIR, "AI_RAG_Engineer_JD.txt")
                
                cl_output = optimizer.generate_cover_letter(
                    cl_cand_name, r_text, j_text, company_name=cl_company, role_title=cl_role
                )
                st.markdown("### 📄 Generated Cover Letter:")
                st.text_area("Cover Letter Text", cl_output, height=350)
                st.download_button("📥 Download Cover Letter (.txt)", cl_output, file_name=f"Cover_Letter_{cl_cand_name.replace(' ', '_')}.txt")

# ==============================================================================
# TAB 5: SQL RECRUITER ANALYTICS & DATABASE
# ==============================================================================
with tabs[4]:
    st.subheader("📊 SQL Recruitment Analytics & Talent Pool")
    
    stats = db.get_aggregate_stats()
    
    kpi_c1, kpi_c2, kpi_c3 = st.columns(3)
    with kpi_c1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value" style="color: #6366F1;">{stats['total_screened']}</div>
            <div class="kpi-label">Total Screened Resumes</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi_c2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value" style="color: #10B981;">{stats['avg_score']}%</div>
            <div class="kpi-label">Average Match Score</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi_c3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value" style="color: #F59E0B;">{stats['top_tier_count']}</div>
            <div class="kpi-label">Top Tier Matches (85%+)</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    
    if stats["top_missing_skills"]:
        st.markdown("##### 📉 Most Common Skill Gaps Across Applicants")
        df_gaps = pd.DataFrame(stats["top_missing_skills"], columns=["Skill", "Frequency"])
        fig_gaps = px.bar(df_gaps, x="Skill", y="Frequency", color="Frequency", color_continuous_scale="Reds")
        fig_gaps.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300)
        st.plotly_chart(fig_gaps, use_container_width=True)

    st.markdown("##### 🗄️ Historical Evaluation Records in SQLite")
    all_evals = db.get_all_evaluations()
    if all_evals:
        df_hist = pd.DataFrame([{
            "ID": e["id"],
            "Candidate": e["candidate_name"],
            "Job Title": e["job_title"],
            "Company": e["company"],
            "Overall": f"{e['overall_score']}%",
            "Semantic": f"{e['semantic_score']}%",
            "Skill": f"{e['skill_score']}%",
            "Tier": e["tier"],
            "Date": e["created_at"]
        } for e in all_evals])
        st.dataframe(df_hist, use_container_width=True, hide_index=True)
    else:
        st.info("No evaluations recorded in database yet. Save evaluations from the Single Candidate Match tab to see history here!")

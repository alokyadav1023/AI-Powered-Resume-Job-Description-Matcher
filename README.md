# 🎯 AI-Powered Resume & Job Description Matcher

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NVIDIA NIM](https://img.shields.io/badge/NVIDIA%20NIM-Nemotron--3-76B900?logo=nvidia&logoColor=white)](https://build.nvidia.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.42+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![RAG Engine](https://img.shields.io/badge/RAG-Vector%20Search-blueviolet)](https://github.com/alokyadav1023/AI-Powered-Resume-Job-Description-Matcher)
[![Tests](https://img.shields.io/badge/Tests-10%2F10%20Passing-success?logo=pytest&logoColor=white)](https://github.com/alokyadav1023/AI-Powered-Resume-Job-Description-Matcher)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An enterprise-grade, intelligent candidate screening and talent intelligence platform powered by **Python, NLP, Semantic Vector Embeddings, NVIDIA NIM Nemotron-3, Multi-Agent LLMs, RAG Knowledge Search, SQL, and Streamlit**.

---

## 🌟 Executive Project Overview

- **Role**: AI / Full-Stack Engineer (Self Guided, Team Size: 1)
- **GitHub Repository**: [https://github.com/alokyadav1023/AI-Powered-Resume-Job-Description-Matcher](https://github.com/alokyadav1023/AI-Powered-Resume-Job-Description-Matcher)
- **Live Public URL**: [https://subcommittee-gamecube-writings-restrict.trycloudflare.com](https://subcommittee-gamecube-writings-restrict.trycloudflare.com)
- **Local URL**: [http://localhost:8501](http://localhost:8501)
- **Core Functionality**:
  - Automatically parses PDF, DOCX, and TXT resumes and extracts structured sections, contact metadata, and technical skills.
  - Compares resumes against target Job Descriptions using a **Hybrid Compatibility Scoring Engine** (combining dense neural embeddings, multi-domain skill taxonomy matching, ATS readability analysis, and experience alignment).
  - Deploys a **Multi-Agent AI Panel** comprising an **ATS Scanner Agent**, **HR Recruiter Agent**, and **Technical Hiring Lead Agent** for 360-degree candidate evaluations.
  - Features an **Interactive RAG Knowledge Assistant** allowing recruiters to query candidate experience and job requirements with cited document snippets.
  - Includes an **AI Resume Optimizer** with a **STAR (Situation, Task, Action, Result) Bullet Point Rewriter** and custom **Cover Letter Generator**.
  - Provides **Batch Screening Leaderboards** to rank hundreds of candidate resumes simultaneously with CSV export.
  - Stores screening records in a **Relational SQLite Database** with executive recruiter analytics and talent pool search.

---

## 🏛️ System Architecture

`
                               ┌─────────────────────────────────┐
                               │   Streamlit Web User Interface  │
                               └────────────────┬────────────────┘
                                                │
                 ┌──────────────────────────────┴──────────────────────────────┐
                 ▼                                                             ▼
    ┌─────────────────────────┐                                   ┌─────────────────────────┐
    │   Resume Ingestion &    │                                   │ Job Description Parser  │
    │   Section Segmenter     │                                   │    & Taxonomy Filter    │
    └────────────┬────────────┘                                   └────────────┬────────────┘
                 │                                                             │
                 ├──────────────────────────────┬──────────────────────────────┤
                 ▼                              ▼                              ▼
    ┌─────────────────────────┐    ┌─────────────────────────┐    ┌─────────────────────────┐
    │  NLP Skill Taxonomy     │    │   Semantic Embeddings   │    │   RAG Vector Chunker    │
    │   Engine (1500+ Skills) │    │  (SentenceTransformer)  │    │   & In-Memory Search    │
    └────────────┬────────────┘    └────────────┬────────────┘    └────────────┬────────────┘
                 │                              │                              │
                 └──────────────────────┬───────┘                              │
                                        ▼                                      ▼
                           ┌─────────────────────────┐            ┌─────────────────────────┐
                           │   Hybrid Compatibility  │            │  RAG Knowledge Search   │
                           │      Scoring Engine     │            │    Conversational Q&A   │
                           └────────────┬────────────┘            └─────────────────────────┘
                                        │
                 ┌──────────────────────┴──────────────────────┐
                 ▼                                             ▼
    ┌─────────────────────────┐                   ┌─────────────────────────┐
    │   Multi-Agent AI Panel  │                   │   Relational SQL Layer  │
    │ • ATS Scanner Agent     │                   │ • Candidate Profiles    │
    │ • HR Recruiter Agent    │                   │ • Job Descriptions      │
    │ • Tech Lead Agent       │                   │ • Historical Evals      │
    └─────────────────────────┘                   └─────────────────────────┘
`

---

## 🚀 Key Features

### 1. 🎯 Single Candidate Screening & Deep Dive
- Upload candidate resumes (PDF, DOCX, TXT) or choose from pre-loaded sample profiles.
- Select or input custom job descriptions.
- Instant calculation of **Overall Match %**, **Semantic Similarity %**, **Hard Skills Match %**, **ATS Readiness %**, and **Experience Alignment %**.
- Interactive **Plotly Radar Chart** and **Section Similarity Bar Chart**.
- Categorized skill breakdown: **Matched Skills**, **Missing Must-Haves**, and **Additional Skills**.
- **Multi-Agent AI Review**:
  - 📄 **ATS Scanner Agent**: Formatting score, keyword density, quantified metrics detection.
  - 👔 **HR Recruiter Agent**: Culture fit, career trajectory, red flags/stability.
  - 💻 **Technical Lead Agent**: Technical depth, core competencies, knowledge gaps, and hire verdict.
- **Personalized Upskilling Roadmap**: Priority study topics and practical portfolio project ideas.
- **Tailored Interview Questions**: 5 customized technical & behavioral questions probing candidate gaps with model answer guidelines.

### 2. 👥 Batch Screening & Recruiter Leaderboard
- Upload multiple resumes simultaneously.
- Evaluates and ranks all candidates against a single JD in seconds.
- Interactive candidate comparison matrix & instant **CSV Leaderboard Export**.

### 3. 💬 RAG Knowledge Search & Recruiter Q&A
- Indexes resume paragraphs and JD requirements into searchable vector chunks.
- Ask questions like: *"Does the candidate have production Kubernetes experience?"* or *"What was their biggest achievement at their previous company?"*
- Answers include confidence scores and exact cited excerpts.

### 4. ✍️ Resume Optimizer & Career Tools
- **STAR Bullet Rewriter**: Rewrites weak draft bullet points into 3 high-impact variations (Performance-focused, Architecture-focused, Delivery-focused) with quantifiable metrics.
- **Tailored Cover Letter Generator**: Generates customized cover letters matching candidate experience to target company roles.

### 5. 📊 SQL Recruitment Analytics & Talent Pool
- Relational SQLite database tracking candidate records, job postings, and evaluation history.
- Recruiter analytics dashboard: Average candidate scores, top-tier match ratios, and top missing skill trends across the applicant pool.

---

## 🛠️ Quick Start & Installation

### Prerequisites
- Python 3.10+ (Installed automatically via uv)

### 1. Activate Environment & Run
`ash
# In PowerShell / Command Prompt:
.venv\Scripts\streamlit run app.py
`

### 2. Run Automated Test Suite
`ash
 = "."
.venv\Scripts\python.exe -m pytest -v
`

---

## 📁 Project Structure

`
├── core/
│   ├── parser.py          # PDF/DOCX/TXT extraction, contact metadata & section segmentation
│   ├── nlp_engine.py      # Multi-domain skill taxonomy (1500+ skills) & regex matcher
│   ├── embeddings.py      # SentenceTransformer & TF-IDF semantic similarity engine
│   ├── scoring.py         # Multi-metric hybrid scoring & ATS quality evaluation
│   ├── agents.py          # Multi-agent LLM evaluators (ATS, HR, Technical Lead)
│   ├── rag_engine.py      # RAG document chunking, indexing & conversational search
│   ├── optimizer.py       # STAR bullet point rewriter & cover letter generator
│   └── database.py        # SQLAlchemy SQLite models, CRUD & recruiter analytics
├── sample_data/
│   ├── sample_resumes/    # Pre-loaded realistic sample resumes (AI Eng, FullStack, Data Analyst)
│   └── sample_jds/        # Pre-loaded sample job descriptions
├── styles/
│   └── custom.css         # Modern glassmorphism UI styling
├── tests/
│   ├── test_parser.py     # Parser unit tests
│   ├── test_nlp.py        # NLP skill extraction tests
│   ├── test_scoring.py    # Scoring formula tests
│   ├── test_database.py   # Database CRUD tests
│   └── test_e2e.py        # Full pipeline integration tests
├── app.py                 # Main Streamlit Dashboard
├── requirements.txt       # Dependencies
└── README.md              # Project Documentation & Showcase Notes
`

---

## 💼 Resume / Portfolio Bullet Points (Ready to Copy)

> **AI-Powered Resume & Job Description Matcher** *(Python, NLP, LLMs, Sentence-Transformers, RAG, Streamlit, SQL)*
> - Architected an enterprise-grade AI resume screening platform analyzing resumes against job descriptions with a hybrid scoring engine combining dense neural embeddings (SentenceTransformers), multi-domain NLP skill taxonomy matching (1500+ skills), and ATS readability checks.
> - Implemented a Multi-Agent AI evaluation panel (ATS Scanner, HR Recruiter, Technical Lead) and an interactive RAG conversational search engine for semantic question answering over candidate dossiers.
> - Built a high-performance Streamlit dashboard featuring single candidate deep dives with Plotly radar charts, batch candidate ranking leaderboards with CSV export, STAR-framework resume bullet rewriters, and an SQLite talent analytics database.

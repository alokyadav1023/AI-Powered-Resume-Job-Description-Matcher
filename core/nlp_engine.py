import re
from typing import Dict, List, Set, Tuple, Any

# Extensive multi-domain skill taxonomy
SKILL_TAXONOMY: Dict[str, List[str]] = {
    "Programming Languages": [
        "python", "javascript", "typescript", "java", "c++", "c#", "c", "go", "golang",
        "rust", "ruby", "php", "swift", "kotlin", "scala", "r", "matlab", "dart",
        "perl", "bash", "shell", "powershell", "sql", "html", "css", "solidity"
    ],
    "AI, ML & Data Science": [
        "machine learning", "deep learning", "nlp", "natural language processing",
        "computer vision", "llm", "large language models", "rag", "retrieval augmented generation",
        "langchain", "llamaindex", "huggingface", "transformers", "pytorch", "tensorflow",
        "keras", "scikit-learn", "sklearn", "spacy", "nltk", "opencv", "xgboost",
        "lightgbm", "catboost", "pandas", "numpy", "scipy", "embeddings", "vector database",
        "chromadb", "faiss", "pinecone", "weaviate", "qdrant", "milvus", "fine-tuning",
        "prompt engineering", "agentic ai", "ai agents", "bert", "gpt", "gemini",
        "reinforcement learning", "generative ai", "genai", "diffusion models", "stable diffusion"
    ],
    "Web & Backend Frameworks": [
        "django", "fastapi", "flask", "spring boot", "spring", "express", "express.js",
        "nestjs", "node.js", "nodejs", "react", "react.js", "next.js", "nextjs", "vue",
        "vue.js", "angular", "svelte", "ruby on rails", "laravel", "asp.net", ".net",
        "rest api", "graphql", "grpc", "websocket", "microservices", "celery", "redis"
    ],
    "Cloud & DevOps": [
        "aws", "amazon web services", "azure", "gcp", "google cloud", "google cloud platform",
        "docker", "kubernetes", "k8s", "terraform", "ansible", "jenkins", "gitlab ci",
        "github actions", "ci/cd", "helm", "prometheus", "grafana", "linux", "nginx",
        "apache", "serverless", "lambda", "ecs", "eks", "cloudformation", "kafka", "rabbitmq"
    ],
    "Databases & Big Data": [
        "postgresql", "postgres", "mysql", "sqlite", "mongodb", "redis", "cassandra",
        "elasticsearch", "dynamodb", "neo4j", "snowflake", "bigquery", "redshift",
        "spark", "apache spark", "pyspark", "hadoop", "databricks", "dbt", "airflow",
        "etl", "data warehousing", "data modeling"
    ],
    "System Design & Architecture": [
        "system design", "distributed systems", "microservices architecture", "scalability",
        "high availability", "load balancing", "caching", "design patterns", "oop",
        "object-oriented programming", "domain-driven design", "event-driven architecture",
        "solid principles", "api design"
    ],
    "Testing & Quality Assurance": [
        "pytest", "unittest", "jest", "mocha", "selenium", "cypress", "playwright",
        "junit", "postman", "tdd", "test-driven development", "bdd", "integration testing",
        "e2e testing", "load testing"
    ],
    "Tools & Platforms": [
        "git", "github", "gitlab", "jira", "confluence", "bitbucket", "vscode",
        "pycharm", "jupyter", "postman", "docker desktop", "linux", "agile", "scrum", "kanban"
    ],
    "Soft Skills & Leadership": [
        "leadership", "communication", "teamwork", "problem solving", "critical thinking",
        "time management", "adaptability", "mentorship", "collaboration", "stakeholder management",
        "cross-functional", "project management", "analytical thinking", "presentation skills"
    ]
}

# Inverted mapping: Skill Name -> Category
SKILL_TO_CATEGORY: Dict[str, str] = {}
for category, skills in SKILL_TAXONOMY.items():
    for skill in skills:
        SKILL_TO_CATEGORY[skill.lower()] = category


def build_skill_patterns() -> List[Tuple[str, re.Pattern, str]]:
    """Compile optimized regular expressions for skill extraction."""
    patterns = []
    sorted_skills = sorted(SKILL_TO_CATEGORY.keys(), key=len, reverse=True)
    
    for skill in sorted_skills:
        cat = SKILL_TO_CATEGORY[skill]
        escaped = re.escape(skill)
        
        # Exact boundary regex
        if skill == "c":
            pattern = re.compile(r'(?<![a-zA-Z0-9_])C(?![a-zA-Z0-9_#+])')
        elif skill == "r":
            pattern = re.compile(r'(?<![a-zA-Z0-9_])R(?![a-zA-Z0-9_])')
        elif skill == "c++":
            pattern = re.compile(r'(?<![a-zA-Z0-9_])C\+\+(?![a-zA-Z0-9_])', re.IGNORECASE)
        elif skill == "c#":
            pattern = re.compile(r'(?<![a-zA-Z0-9_])C#(?![a-zA-Z0-9_])', re.IGNORECASE)
        elif skill == "go":
            pattern = re.compile(r'(?:(?<![a-zA-Z0-9_])Go(?![a-zA-Z0-9_])|\bgolang\b)', re.IGNORECASE)
        elif skill == ".net":
            pattern = re.compile(r'(?<![a-zA-Z0-9_])\.NET(?![a-zA-Z0-9_])', re.IGNORECASE)
        else:
            pattern = re.compile(rf'\b{escaped}\b', re.IGNORECASE)
            
        patterns.append((skill, pattern, cat))
    return patterns


COMPILED_SKILL_PATTERNS = build_skill_patterns()


def extract_skills(text: str) -> Dict[str, Any]:
    """
    Extract skills from text, categorized by domain, and compute frequency & density.
    """
    if not text:
        return {"skills_by_category": {}, "all_skills": [], "skill_counts": {}, "total_unique": 0}

    found_skills_dict: Dict[str, Set[str]] = {}
    skill_counts: Dict[str, int] = {}
    matched_all: Set[str] = set()

    for skill, pattern, category in COMPILED_SKILL_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            count = len(matches)
            skill_canonical = skill.title() if len(skill) > 3 else skill.upper()
            
            # Format specific acronyms
            if skill in ["nlp", "llm", "rag", "aws", "gcp", "sql", "html", "css", "ci/cd", "rest api", "etl", "k8s", "oop", "tdd", "bdd", "ai", "genai", "kpis"]:
                skill_canonical = skill.upper()
            elif skill in ["node.js", "nodejs"]:
                skill_canonical = "Node.js"
            elif skill in ["react", "react.js"]:
                skill_canonical = "React"
            elif skill in ["vue", "vue.js"]:
                skill_canonical = "Vue.js"
            elif skill in ["next.js", "nextjs"]:
                skill_canonical = "Next.js"
            elif skill in ["scikit-learn", "sklearn"]:
                skill_canonical = "Scikit-Learn"

            matched_all.add(skill_canonical)
            skill_counts[skill_canonical] = count
            
            if category not in found_skills_dict:
                found_skills_dict[category] = set()
            found_skills_dict[category].add(skill_canonical)

    categorized_result = {k: sorted(list(v)) for k, v in sorted(found_skills_dict.items())}
    all_skills_sorted = sorted(list(matched_all))

    return {
        "skills_by_category": categorized_result,
        "all_skills": all_skills_sorted,
        "skill_counts": skill_counts,
        "total_unique": len(all_skills_sorted)
    }


def compare_skills(resume_skills: List[str], jd_skills: List[str]) -> Dict[str, Any]:
    """
    Compare resume skills against job description skills.
    Returns matched skills, missing skills, additional resume skills, and overlap ratio.
    """
    res_set = {s.lower(): s for s in resume_skills}
    jd_set = {s.lower(): s for s in jd_skills}

    matched_keys = set(res_set.keys()).intersection(set(jd_set.keys()))
    missing_keys = set(jd_set.keys()) - set(res_set.keys())
    extra_keys = set(res_set.keys()) - set(jd_set.keys())

    matched_skills = sorted([jd_set[k] for k in matched_keys])
    missing_skills = sorted([jd_set[k] for k in missing_keys])
    extra_skills = sorted([res_set[k] for k in extra_keys])

    total_jd = len(jd_set)
    match_ratio = (len(matched_skills) / total_jd) if total_jd > 0 else 1.0

    return {
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "extra_skills": extra_skills,
        "matched_count": len(matched_skills),
        "missing_count": len(missing_skills),
        "total_jd_skills": total_jd,
        "match_ratio": round(match_ratio * 100, 2)
    }


def extract_experience_years(text: str) -> Dict[str, Any]:
    """Estimate total years of experience stated in text."""
    patterns = [
        r'(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:experience|exp)',
        r'(?:experience|exp)(?:\s+of)?\s+(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)'
    ]
    years_found = []
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            try:
                years_found.append(float(m.group(1)))
            except ValueError:
                continue
    max_years = max(years_found) if years_found else 0.0
    return {
        "max_years_mentioned": max_years,
        "all_years_detected": years_found
    }

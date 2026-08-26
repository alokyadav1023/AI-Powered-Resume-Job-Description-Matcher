import pytest
from core.nlp_engine import extract_skills, compare_skills, extract_experience_years

def test_extract_skills():
    text = '''
    We are seeking a senior engineer proficient in Python, PyTorch, LangChain, RAG,
    FastAPI, Docker, Kubernetes, AWS, SQL, and PostgreSQL with strong leadership and communication.
    '''
    res = extract_skills(text)
    skills = [s.lower() for s in res['all_skills']]
    assert 'python' in skills
    assert 'pytorch' in skills
    assert 'langchain' in skills
    assert 'rag' in skills
    assert 'fastapi' in skills
    assert 'docker' in skills
    assert 'kubernetes' in skills
    assert 'aws' in skills

def test_compare_skills():
    resume_skills = ['Python', 'Docker', 'FastAPI', 'SQL', 'Git']
    jd_skills = ['Python', 'Docker', 'Kubernetes', 'AWS', 'SQL']

    comp = compare_skills(resume_skills, jd_skills)
    assert 'Python' in comp['matched_skills']
    assert 'Docker' in comp['matched_skills']
    assert 'SQL' in comp['matched_skills']
    assert 'Kubernetes' in comp['missing_skills']
    assert 'AWS' in comp['missing_skills']
    assert 'Git' in comp['extra_skills']
    assert comp['match_ratio'] == 60.0

def test_extract_experience_years():
    text = 'Senior Engineer with 5+ years of experience building distributed systems.'
    res = extract_experience_years(text)
    assert res['max_years_mentioned'] == 5.0

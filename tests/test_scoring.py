import pytest
from core.scoring import calculate_compatibility_score, calculate_ats_quality_score

def test_ats_quality_score():
    parsed_resume = {
        'raw_text': 'Achieved 45% increase in throughput and reduced latency by 3x across 10+ microservices.',
        'sections': {'skills': 'Python, SQL', 'experience': 'Worked at ABC', 'education': 'BS in CS'},
        'contacts': {'email': 'test@example.com', 'phone': '+1234567890', 'linkedin': 'linkedin.com/in/test'},
        'word_count': 350
    }
    ats = calculate_ats_quality_score(parsed_resume)
    assert ats['ats_score'] >= 80
    assert ats['metrics_found_count'] >= 2

def test_calculate_compatibility_score():
    parsed_resume = {
        'raw_text': 'Alex Morgan, Senior AI Engineer with 6+ years of experience.',
        'sections': {'skills': 'Python, PyTorch', 'experience': 'Apex Systems', 'education': 'Stanford'},
        'contacts': {'email': 'alex@test.com', 'phone': '1234567890'},
        'word_count': 300
    }
    jd_text = 'Looking for an AI engineer with Python, PyTorch, and 4+ years experience.'
    skill_comp = {'match_ratio': 85.0, 'matched_skills': ['Python', 'PyTorch'], 'missing_skills': []}
    section_sims = {'overall': 88.0, 'experience': 85.0, 'skills': 90.0, 'summary': 80.0}

    score_data = calculate_compatibility_score(parsed_resume, jd_text, skill_comp, section_sims)
    assert 0 <= score_data['overall_score'] <= 100
    assert score_data['tier'] is not None

import os
import pytest
from core.database import DatabaseManager

def test_database_crud(tmp_path):
    db_file = str(tmp_path / 'test_matcher.db')
    db = DatabaseManager(db_file)

    candidate_data = {
        'name': 'Alex Morgan',
        'filename': 'resume.pdf',
        'raw_text': 'Resume content',
        'contacts': {'email': 'alex@test.com', 'phone': '1234567890'}
    }
    jd_data = {
        'title': 'Senior AI Engineer',
        'company': 'Nexus AI',
        'department': 'R&D',
        'raw_text': 'JD content',
        'skills': ['Python', 'PyTorch']
    }
    score_data = {
        'overall_score': 92.5,
        'semantic_score': 90.0,
        'skill_score': 95.0,
        'ats_score': 92.0,
        'experience_score': 100.0,
        'tier': '🌟 Top Tier Match',
        'section_similarities': {'overall': 90.0}
    }
    skill_comp = {'matched_skills': ['Python', 'PyTorch'], 'missing_skills': []}
    agent_eval = {'ats_agent': {'formatting_score': 92}}

    eval_id = db.save_evaluation(candidate_data, jd_data, score_data, skill_comp, agent_eval)
    assert eval_id > 0

    all_evals = db.get_all_evaluations()
    assert len(all_evals) == 1
    assert all_evals[0]['candidate_name'] == 'Alex Morgan'

    stats = db.get_aggregate_stats()
    assert stats['total_screened'] == 1
    assert stats['avg_score'] == 92.5

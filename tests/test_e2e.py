import os
import pytest
from core.parser import parse_resume
from core.nlp_engine import extract_skills, compare_skills
from core.embeddings import get_embedding_engine
from core.scoring import calculate_compatibility_score
from core.agents import MultiAgentEvaluator
from core.rag_engine import RAGEngine
from core.optimizer import ResumeOptimizer
from core.database import DatabaseManager

def test_full_pipeline(tmp_path):
    # 1. Load sample resume and JD
    res_path = os.path.join('sample_data', 'sample_resumes', 'Senior_AI_ML_Engineer_Resume.txt')
    jd_path = os.path.join('sample_data', 'sample_jds', 'AI_RAG_Engineer_JD.txt')
    
    with open(res_path, 'r', encoding='utf-8') as f:
        res_text = f.read()
    with open(jd_path, 'r', encoding='utf-8') as f:
        jd_text = f.read()

    # 2. Parse resume
    parsed = parse_resume(res_text.encode('utf-8'), 'Senior_AI_ML_Engineer_Resume.txt')
    assert 'Alex Morgan' in parsed['name']
    assert parsed['contacts']['email'] == 'alex.morgan.ai@email.com'
    assert parsed['sections']['experience'] != ''

    # 3. NLP & Skills
    res_skills = extract_skills(parsed['raw_text'])
    jd_skills = extract_skills(jd_text)
    comp = compare_skills(res_skills['all_skills'], jd_skills['all_skills'])
    assert len(comp['matched_skills']) >= 5
    assert 'Python' in comp['matched_skills']

    # 4. Embeddings & Scoring
    emb_engine = get_embedding_engine()
    sec_sims = emb_engine.compute_section_similarities(parsed['sections'], jd_text)
    score_res = calculate_compatibility_score(parsed, jd_text, comp, sec_sims)
    assert score_res['overall_score'] >= 75
    assert 'Top' in score_res['tier'] or 'Strong' in score_res['tier']

    # 5. Multi-Agent Evaluation
    evaluator = MultiAgentEvaluator(provider='heuristic')
    agent_eval = evaluator.evaluate_all_agents(
        parsed['raw_text'], jd_text, comp['matched_skills'], comp['missing_skills'], score_res
    )
    assert 'ats_agent' in agent_eval
    assert 'hr_agent' in agent_eval
    assert 'tech_lead_agent' in agent_eval

    # 6. RAG Engine
    rag = RAGEngine(parsed['raw_text'], jd_text, parsed['name'])
    rag_ans = rag.answer_query('What is the candidate experience with LangChain and RAG?', evaluator=evaluator)
    assert len(rag_ans['sources']) > 0
    assert rag_ans['answer'] != ''

    # 7. Optimizer
    optimizer = ResumeOptimizer(evaluator=evaluator)
    rewritten = optimizer.rewrite_bullet_point('Built models in Python', target_jd_text=jd_text, target_skills=['Python', 'FastAPI'])
    assert 'Option 1' in rewritten['rewritten_options']

    cover_letter = optimizer.generate_cover_letter('Alex Morgan', parsed['raw_text'], jd_text)
    assert 'Alex Morgan' in cover_letter
    assert 'Hiring Manager' in cover_letter

    # 8. Database using tmp_path
    db_file = str(tmp_path / 'test_e2e.db')
    db = DatabaseManager(db_file)
    eval_id = db.save_evaluation(
        parsed,
        {'title': 'Senior AI Engineer', 'company': 'Nexus AI', 'department': 'AI', 'raw_text': jd_text, 'skills': jd_skills['all_skills']},
        score_res,
        comp,
        agent_eval
    )
    assert eval_id > 0
    db.engine.dispose()

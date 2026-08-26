import os
import pytest
from core.parser import (
    extract_contact_info,
    extract_candidate_name,
    segment_resume_sections,
    parse_resume
)

def test_extract_contact_info():
    sample_text = '''
    John Doe
    Email: john.doe@example.com
    Phone: +1 (555) 123-4567
    LinkedIn: linkedin.com/in/johndoe-ai
    GitHub: github.com/johndoe-dev
    Portfolio: https://johndoe.me
    '''
    contacts = extract_contact_info(sample_text)
    assert contacts['email'] == 'john.doe@example.com'
    assert '555' in contacts['phone']
    assert 'johndoe-ai' in contacts['linkedin']
    assert 'johndoe-dev' in contacts['github']
    assert 'johndoe.me' in contacts['portfolio']

def test_extract_candidate_name():
    text = '''
    ALEXANDER MORGAN
    alex@test.com | (555) 987-6543
    Senior AI Engineer
    '''
    name = extract_candidate_name(text)
    assert 'Alexander Morgan' in name or 'ALEXANDER MORGAN' in name

def test_segment_resume_sections():
    sample_resume = '''
    ALEX MORGAN
    alex@test.com
    
    PROFESSIONAL SUMMARY
    Experienced AI Engineer building LLMs.
    
    TECHNICAL SKILLS
    Python, PyTorch, LangChain, AWS.
    
    WORK EXPERIENCE
    Lead AI Engineer at Apex Systems.
    
    EDUCATION
    MS in Computer Science, Stanford University.
    '''
    sections = segment_resume_sections(sample_resume)
    assert 'skills' in sections
    assert 'experience' in sections
    assert 'education' in sections
    assert 'summary' in sections
    assert 'Python' in sections['skills'] or 'LangChain' in sections['skills']

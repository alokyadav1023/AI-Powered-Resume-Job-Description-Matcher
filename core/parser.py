import re
import io
from typing import Dict, Any, Optional, List

try:
    import pypdf
except ImportError:
    pypdf = None

try:
    import docx
except ImportError:
    docx = None


def extract_text_from_pdf(file_bytes_or_path) -> str:
    """Extract clean text from PDF file bytes or file path."""
    text_content = []
    if isinstance(file_bytes_or_path, (str, bytes)):
        pdf_stream = io.BytesIO(file_bytes_or_path) if isinstance(file_bytes_or_path, bytes) else file_bytes_or_path
    else:
        pdf_stream = file_bytes_or_path

    if pypdf is not None:
        try:
            reader = pypdf.PdfReader(pdf_stream)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_content.append(page_text)
        except Exception as e:
            return f"Error extracting PDF text: {e}"
    else:
        return "pypdf library not available."

    return "\n".join(text_content).strip()


def extract_text_from_docx(file_bytes_or_path) -> str:
    """Extract clean text from DOCX file bytes or file path."""
    if docx is None:
        return "python-docx library not available."
    try:
        if isinstance(file_bytes_or_path, bytes):
            doc_stream = io.BytesIO(file_bytes_or_path)
            doc = docx.Document(doc_stream)
        else:
            doc = docx.Document(file_bytes_or_path)
        
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)
        return "\n".join(paragraphs).strip()
    except Exception as e:
        return f"Error extracting DOCX text: {e}"


def extract_text_from_txt(file_bytes_or_path) -> str:
    """Extract clean text from TXT file bytes or file path."""
    if isinstance(file_bytes_or_path, bytes):
        for enc in ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']:
            try:
                return file_bytes_or_path.decode(enc).strip()
            except UnicodeDecodeError:
                continue
        return file_bytes_or_path.decode('utf-8', errors='ignore').strip()
    elif isinstance(file_bytes_or_path, str):
        with open(file_bytes_or_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read().strip()
    elif hasattr(file_bytes_or_path, 'read'):
        content = file_bytes_or_path.read()
        if isinstance(content, bytes):
            return extract_text_from_txt(content)
        return str(content).strip()
    return str(file_bytes_or_path)


def extract_text(file_obj, filename: str) -> str:
    """Main generic dispatcher to extract text from any supported file."""
    ext = filename.lower().split('.')[-1] if '.' in filename else 'txt'
    
    if hasattr(file_obj, 'getvalue'):
        data = file_obj.getvalue()
    elif hasattr(file_obj, 'read'):
        data = file_obj.read()
    else:
        data = file_obj

    if ext == 'pdf':
        return extract_text_from_pdf(data)
    elif ext in ['docx', 'doc']:
        return extract_text_from_docx(data)
    else:
        return extract_text_from_txt(data)


def extract_contact_info(text: str) -> Dict[str, Any]:
    """Extract email, phone, LinkedIn, GitHub, and portfolio links from text."""
    contacts = {
        "email": None,
        "phone": None,
        "linkedin": None,
        "github": None,
        "portfolio": None
    }
    
    # Email pattern
    email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    emails = re.findall(email_pattern, text)
    if emails:
        contacts["email"] = emails[0]
        
    # Phone pattern (International & domestic formats)
    phone_pattern = r'(?:(?:\+|00)?\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{3,5}'
    phones = re.findall(phone_pattern, text)
    valid_phones = []
    for p in phones:
        cleaned = re.sub(r'[^\d+]', '', p)
        if 9 <= len(cleaned) <= 15 and not cleaned.isdigit() or len(re.sub(r'\D', '', p)) in range(10, 14):
            valid_phones.append(p.strip())
    if valid_phones:
        contacts["phone"] = valid_phones[0]
        
    # LinkedIn pattern
    linkedin_pattern = r'(?:https?:\/\/)?(?:www\.)?linkedin\.com\/(?:in|profile)\/([a-zA-Z0-9_-]+)'
    linkedin_match = re.search(linkedin_pattern, text, re.IGNORECASE)
    if linkedin_match:
        contacts["linkedin"] = f"https://linkedin.com/in/{linkedin_match.group(1)}"
        
    # GitHub pattern
    github_pattern = r'(?:https?:\/\/)?(?:www\.)?github\.com\/([a-zA-Z0-9_-]+)'
    github_match = re.search(github_pattern, text, re.IGNORECASE)
    if github_match:
        contacts["github"] = f"https://github.com/{github_match.group(1)}"
        
    # Portfolio / Web links
    url_pattern = r'https?:\/\/(?!.*(?:linkedin|github)\.com)[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?:\/[^\s]*)?'
    urls = re.findall(url_pattern, text)
    if urls:
        contacts["portfolio"] = urls[0]

    return contacts


def extract_candidate_name(text: str) -> str:
    """Extract likely candidate name from the top header lines of a resume."""
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    disallowed = {'resume', 'curriculum vitae', 'cv', 'contact', 'profile', 'summary', 'experience', 'education', 'skills'}
    
    for line in lines[:6]:
        # Filter out email, phone, URLs
        if '@' in line or 'http' in line or 'www.' in line or re.search(r'\d{5,}', line):
            continue
        # Clean line
        clean_line = re.sub(r'[^a-zA-Z\s]', '', line).strip()
        words = clean_line.split()
        if 2 <= len(words) <= 4:
            if clean_line.lower() not in disallowed:
                return clean_line.title()
                
    if lines:
        first_clean = re.sub(r'[^a-zA-Z\s]', '', lines[0]).strip()
        if 2 <= len(first_clean.split()) <= 4:
            return first_clean.title()
            
    return "Candidate"


def segment_resume_sections(text: str) -> Dict[str, str]:
    """Segment resume text into standard sections: summary, experience, education, skills, projects, certifications."""
    section_headers = {
        "summary": ["summary", "professional summary", "profile", "about me", "career objective", "objective"],
        "skills": ["skills", "technical skills", "core competencies", "technologies", "expertise", "skills & tools", "technical proficiencies"],
        "experience": ["experience", "work experience", "professional experience", "employment history", "work history", "career history"],
        "education": ["education", "academic background", "qualifications", "academic history", "educational qualifications"],
        "projects": ["projects", "personal projects", "academic projects", "key projects", "notable projects"],
        "certifications": ["certifications", "certificates", "licenses", "courses", "accreditations"],
        "awards": ["awards", "honors", "achievements", "accomplishments"]
    }
    
    lines = text.split('\n')
    header_positions = []
    
    for idx, line in enumerate(lines):
        clean = line.strip().lower()
        clean = re.sub(r'[:|\-_*#]', '', clean).strip()
        if not clean or len(clean) > 40:
            continue
            
        for sec_name, synonyms in section_headers.items():
            if clean in synonyms or any(syn == clean for syn in synonyms):
                header_positions.append((idx, sec_name))
                break

    sections: Dict[str, str] = {
        "summary": "",
        "skills": "",
        "experience": "",
        "education": "",
        "projects": "",
        "certifications": "",
        "awards": "",
        "raw_text": text
    }
    
    if not header_positions:
        sections["summary"] = "\n".join(lines[:10])
        sections["experience"] = "\n".join(lines[10:40]) if len(lines) > 10 else ""
        sections["skills"] = text
        return sections

    header_positions.sort(key=lambda x: x[0])
    
    for i in range(len(header_positions)):
        current_idx, current_sec = header_positions[i]
        next_idx = header_positions[i + 1][0] if i + 1 < len(header_positions) else len(lines)
        section_body = "\n".join(lines[current_idx + 1:next_idx]).strip()
        if sections[current_sec]:
            sections[current_sec] += "\n" + section_body
        else:
            sections[current_sec] = section_body

    return sections


def parse_resume(file_obj, filename: str) -> Dict[str, Any]:
    """Parse resume file and return full structured dictionary."""
    raw_text = extract_text(file_obj, filename)
    contacts = extract_contact_info(raw_text)
    name = extract_candidate_name(raw_text)
    sections = segment_resume_sections(raw_text)
    
    word_count = len(raw_text.split())
    
    return {
        "name": name,
        "filename": filename,
        "contacts": contacts,
        "sections": sections,
        "raw_text": raw_text,
        "word_count": word_count,
        "char_count": len(raw_text)
    }

import io
import re
import fitz  # PyMuPDF
from app.api.schemas import ParsedResume, ParsedJob
from app.core.exceptions import ParseError
from app.utils.skill_taxonomy import COMMON_SKILLS

def extract_skills(text: str) -> list[str]:
    text_lower = text.lower()
    found_skills = set()
    for skill in COMMON_SKILLS:
        # Use word boundaries for strict matching
        if re.search(r'\b' + re.escape(skill) + r'\b', text_lower):
            found_skills.add(skill)
    return list(found_skills)

def extract_experience(text: str) -> float:
    # Look for "X years" or "X+ years"
    matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:\+)?\s*years?', text, re.IGNORECASE)
    if matches:
        # Sum them up or take the max? The prompt says "sum if multiple".
        total = sum(float(m) for m in matches)
        return min(total, 100.0)
    return 0.0

def extract_education_level(text: str) -> int:
    text_lower = text.lower()
    if re.search(r'\b(phd|doctorate)\b', text_lower):
        return 4
    if re.search(r'\b(ms|master|masters|msc)\b', text_lower):
        return 3
    if re.search(r'\b(bs|bachelor|bachelors|bsc|b\.s)\b', text_lower):
        return 2
    if re.search(r'\b(associate|associates)\b', text_lower):
        return 1
    return 0

def extract_email(text: str) -> str | None:
    match = re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)
    return match.group(0) if match else None

def extract_name(text: str) -> str:
    # Best-effort: take the first non-empty line as name
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    if lines:
        return lines[0][:100]  # truncate to 100 chars
    return "Unknown"

def parse_pdf(file_bytes: bytes) -> ParsedResume:
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as e:
        raise ParseError(f"Failed to open PDF: {str(e)}", details={"reason": "FileDataError"})

    if doc.is_encrypted:
        raise ParseError("PDF is encrypted", details={"reason": "EncryptedFile"})

    if len(doc) == 0:
        raise ParseError("PDF has zero pages", details={"reason": "EmptyFileError"})

    full_text = ""
    for page in doc:
        full_text += page.get_text() + "\n"

    if not full_text.strip():
        raise ParseError("PDF contains no text", details={"reason": "EmptyFileError"})

    return ParsedResume(
        full_text=full_text,
        skills=extract_skills(full_text),
        total_experience_years=extract_experience(full_text),
        education_level=extract_education_level(full_text),
        education_field=None,
        full_name=extract_name(full_text),
        email=extract_email(full_text)
    )

def parse_docx(file_bytes: bytes) -> ParsedResume:
    from docx import Document
    try:
        doc = Document(io.BytesIO(file_bytes))
    except Exception as e:
        raise ParseError(f"Failed to open DOCX: {str(e)}", details={"reason": "FileDataError"})

    full_text = "\n".join([p.text for p in doc.paragraphs])
    
    if not full_text.strip():
        raise ParseError("DOCX contains no text", details={"reason": "EmptyFileError"})

    return ParsedResume(
        full_text=full_text,
        skills=extract_skills(full_text),
        total_experience_years=extract_experience(full_text),
        education_level=extract_education_level(full_text),
        education_field=None,
        full_name=extract_name(full_text),
        email=extract_email(full_text)
    )

def parse_job_description(text: str) -> ParsedJob:
    title = extract_name(text)  # best effort: first non-empty line
    skills = extract_skills(text)
    
    text_lower = text.lower()
    required_skills = []
    preferred_skills = []
    
    preferred_idx = text_lower.find("preferred")
    if preferred_idx == -1:
        preferred_idx = text_lower.find("nice to have")
        
    for skill in skills:
        skill_idx = text_lower.find(skill)
        if preferred_idx != -1 and skill_idx > preferred_idx:
            preferred_skills.append(skill)
        else:
            required_skills.append(skill)
            
    min_experience = 0.0
    matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:\+)?\s*years?', text, re.IGNORECASE)
    if matches:
        min_experience = min(float(m) for m in matches)
        
    seniority = 0
    if re.search(r'\b(principal)\b', text_lower):
        seniority = 5
    elif re.search(r'\b(staff)\b', text_lower):
        seniority = 4
    elif re.search(r'\b(senior|snr)\b', text_lower):
        seniority = 3
    elif re.search(r'\b(mid|intermediate)\b', text_lower):
        seniority = 2
    elif re.search(r'\b(junior|jnr)\b', text_lower):
        seniority = 1

    return ParsedJob(
        title=title,
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        min_experience=min_experience,
        seniority_level=seniority,
        education_required=extract_education_level(text)
    )


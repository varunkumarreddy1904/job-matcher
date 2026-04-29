from docx import Document
import os

def create_sample_docx(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    doc = Document()
    doc.add_heading('John Doe', 0)
    doc.add_paragraph('Email: johndoe_docx@example.com')
    doc.add_paragraph('Skills: Python, React, SQL, DOCX')
    doc.add_paragraph('Experience: 5 years of software engineering')
    doc.add_paragraph('Education: BS in Computer Science')
    doc.save(path)

if __name__ == "__main__":
    create_sample_docx("tests/fixtures/sample_resume.docx")

import os
import requests
from reportlab.pdfgen import canvas
import uuid

def generate_resume(path: str, name: str, skills: str, exp: str, edu: str):
    c = canvas.Canvas(path)
    c.drawString(100, 800, name)
    c.drawString(100, 780, f"{name.lower().replace(' ', '')}@example.com")
    c.drawString(100, 760, f"Skills: {skills}")
    c.drawString(100, 740, f"Experience: {exp} years")
    c.drawString(100, 720, f"Education: {edu}")
    c.save()

def main():
    os.makedirs("tests/fixtures/seed", exist_ok=True)
    profiles = [
        ("Alice Senior", "Python, FastAPI, PostgreSQL, Kubernetes, AWS", "7", "MS in Computer Science"),
        ("Bob Junior", "Python, React", "1", "BS in Computer Science"),
        ("Charlie Mid", "Python, FastAPI, SQL", "3", "BS in Computer Science"),
        ("Dave Data", "Python, Pandas, Machine Learning, SQL", "5", "MS in Data Science"),
        ("Eve DevOps", "Kubernetes, Docker, AWS, Terraform, Python", "6", "BS in IT"),
        ("Frank Frontend", "JavaScript, React, TypeScript, HTML, CSS", "4", "Associate in Arts"),
        ("Grace Staff", "Python, Distributed Systems, Go, Kubernetes", "10", "PhD in Computer Science"),
        ("Heidi QA", "Python, Selenium, PyTest", "4", "BS in IT"),
        ("Ivan Backend", "Java, Spring, PostgreSQL", "5", "MS in Computer Science"),
        ("Judy Fullstack", "Python, FastAPI, React, TypeScript", "4", "BS in CS"),
        # Add 10 more to make 20
        ("Kim Cloud", "AWS, Azure, GCP, Python", "5", "BS in CS"),
        ("Leo ML", "Python, PyTorch, TensorFlow, Machine Learning", "3", "MS in CS"),
        ("Mia DBA", "PostgreSQL, MySQL, Oracle, SQL", "8", "BS in IT"),
        ("Nina Sysadmin", "Linux, Bash, Python, Networking", "7", "Associate"),
        ("Oscar Sec", "Python, Security, Penetration Testing", "4", "BS in CS"),
        ("Paul Mobile", "Swift, iOS, Objective-C", "3", "BS in CS"),
        ("Quinn Android", "Kotlin, Android, Java", "4", "BS in CS"),
        ("Rachel PM", "Jira, Agile, Scrum", "5", "MBA"),
        ("Sam Cpp", "C++, C, Embedded", "6", "BS in CS"),
        ("Tom Go", "Go, Kubernetes, Microservices", "3", "MS in CS"),
    ]

    for name, skills, exp, edu in profiles:
        path = f"tests/fixtures/seed/{name.replace(' ', '_')}.pdf"
        generate_resume(path, name, skills, exp, edu)
        
        with open(path, "rb") as f:
            resp = requests.post(
                "http://localhost:8000/candidates/upload",
                files={"file": (f"{name}.pdf", f, "application/pdf")}
            )
            if resp.status_code == 201:
                print(f"Uploaded {name} successfully.")
            else:
                print(f"Failed to upload {name}: {resp.text}")

if __name__ == "__main__":
    main()

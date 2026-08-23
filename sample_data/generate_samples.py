"""Generate sample PDF files in sample_data/ for manual testing and demos."""

import os
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

def create_sample_files():
    os.makedirs("sample_data", exist_ok=True)

    # 1. Senior Python Resume PDF
    c = canvas.Canvas("sample_data/senior_python_resume.pdf", pagesize=letter)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, 750, "Alex Rivera")
    c.setFont("Helvetica", 10)
    c.drawString(50, 735, "alex.rivera@email.com | (555) 234-5678 | San Francisco, CA | linkedin.com/in/alexrivera")
    
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, 705, "PROFESSIONAL SUMMARY")
    c.setFont("Helvetica", 10)
    c.drawString(50, 690, "Senior Backend Developer with 5 years experience architecting high-throughput REST APIs")
    c.drawString(50, 675, "and microservices using Python, FastAPI, PostgreSQL, Redis, and Docker on AWS.")

    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, 645, "WORK EXPERIENCE")
    c.setFont("Helvetica-Bold", 10)
    c.drawString(50, 630, "Senior Backend Engineer - CloudScale Tech (2021 - Present)")
    c.setFont("Helvetica", 10)
    c.drawString(70, 615, "• Designed and scaled FastAPI microservices handling 40,000 requests/sec with Redis.")
    c.drawString(70, 600, "• Optimized PostgreSQL database queries and indexing, cutting response times by 35%.")
    c.drawString(70, 585, "• Containerized core services with Docker and managed AWS ECS deployments.")

    c.setFont("Helvetica-Bold", 10)
    c.drawString(50, 555, "Backend Developer - DataFlow Labs (2019 - 2021)")
    c.setFont("Helvetica", 10)
    c.drawString(70, 540, "• Built RESTful APIs using Python and Flask.")
    c.drawString(70, 525, "• Automated CI/CD pipelines using GitHub Actions and Docker.")

    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, 495, "TECHNICAL SKILLS")
    c.setFont("Helvetica", 10)
    c.drawString(50, 480, "Languages: Python, SQL, Bash")
    c.drawString(50, 465, "Frameworks & Tools: FastAPI, Flask, PostgreSQL, Redis, Docker, AWS ECS, Git")

    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, 435, "EDUCATION")
    c.setFont("Helvetica", 10)
    c.drawString(50, 420, "B.S. in Computer Science - University of Michigan (2019)")
    c.save()

    # 2. Junior Frontend Resume PDF
    c2 = canvas.Canvas("sample_data/junior_frontend_resume.pdf", pagesize=letter)
    c2.setFont("Helvetica-Bold", 16)
    c2.drawString(50, 750, "Samantha Green")
    c2.setFont("Helvetica", 10)
    c2.drawString(50, 735, "samantha.green@email.com | (555) 876-5432 | Austin, TX")
    
    c2.setFont("Helvetica-Bold", 12)
    c2.drawString(50, 705, "SUMMARY")
    c2.setFont("Helvetica", 10)
    c2.drawString(50, 690, "Junior Frontend Developer with 1.5 years experience creating clean web interfaces in React.")

    c2.setFont("Helvetica-Bold", 12)
    c2.drawString(50, 660, "EXPERIENCE")
    c2.setFont("Helvetica-Bold", 10)
    c2.drawString(50, 645, "Frontend Developer - WebCraft Studio (2023 - Present)")
    c2.setFont("Helvetica", 10)
    c2.drawString(70, 630, "• Developed responsive UI components using React, HTML5, CSS3, and JavaScript.")
    c2.drawString(70, 615, "• Integrated frontend forms with backend REST endpoints.")

    c2.setFont("Helvetica-Bold", 12)
    c2.drawString(50, 585, "SKILLS")
    c2.setFont("Helvetica", 10)
    c2.drawString(50, 570, "React, JavaScript, HTML5, CSS3, Tailwind CSS, Figma, Git")

    c2.setFont("Helvetica-Bold", 12)
    c2.drawString(50, 540, "EDUCATION")
    c2.setFont("Helvetica", 10)
    c2.drawString(50, 525, "B.A. in Digital Media - Texas State University (2022)")
    c2.save()

    # 3. Sample Job Description
    with open("sample_data/sample_backend_jd.txt", "w", encoding="utf-8") as f:
        f.write(
            "Job Title: Senior Backend Engineer (Python / FastAPI)\n\n"
            "About the Role:\n"
            "We are seeking an experienced Senior Backend Engineer with 4+ years of hands-on experience "
            "building scalable microservices and RESTful APIs.\n\n"
            "Requirements:\n"
            "- 4+ years of professional backend development with Python\n"
            "- Strong proficiency in FastAPI or Flask\n"
            "- Deep experience with relational databases (PostgreSQL) and caching layers (Redis)\n"
            "- Solid experience containerizing applications with Docker and deploying to AWS cloud\n"
            "- Strong understanding of API design principles, performance optimization, and CI/CD"
        )

    print("Sample data files successfully created in sample_data/")


if __name__ == "__main__":
    create_sample_files()

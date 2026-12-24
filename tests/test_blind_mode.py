"""Blind screening: PII is redacted before any text reaches Gemini."""

from app.parsing.anonymizer import ResumeAnonymizer

RESUME = (
    "Sarah Jenkins\n"
    "sarah.jenkins@techcorp.com | (555) 432-1098 | Austin, TX\n"
    "linkedin.com/in/sarahjenkins | github.com/sjenkins\n\n"
    "SUMMARY\n"
    "Senior Cloud Architect with 6 years experience in AWS, Kubernetes, and Terraform.\n"
    "Sarah Jenkins led cloud migrations for Fortune 500 clients."
)
PII = ["Sarah", "Jenkins", "sarah.jenkins@techcorp.com", "(555) 432-1098", "Austin, TX", "linkedin.com/in/sarahjenkins", "github.com/sjenkins"]


def test_anonymizer_redacts_all_pii_and_keeps_skills():
    anonymized, identities = ResumeAnonymizer.redact_pii(RESUME)
    assert identities["candidate_name"] == "Sarah Jenkins"
    assert identities["email"] == "sarah.jenkins@techcorp.com"
    for item in PII:
        assert item not in anonymized
    for kept in ["AWS", "Kubernetes", "Terraform", "6 years experience"]:
        assert kept in anonymized


def test_anonymizer_handles_pdf_layout_spacing_in_name():
    anonymized, identities = ResumeAnonymizer.redact_pii("Samantha   Green\nReact developer. Samantha Green built UIs.")
    assert identities["candidate_name"] == "Samantha Green"
    assert "Samantha" not in anonymized and "Green" not in anonymized


def test_anonymizer_redacts_indian_phone_and_location():
    text = "Asha Verma\n+91 98765 43210 | Vadodara, Gujarat, India\nPython developer"
    anonymized, _ = ResumeAnonymizer.redact_pii(text)
    for item in ["98765", "43210", "Vadodara", "Gujarat", "India"]:
        assert item not in anonymized
    assert "Python developer" in anonymized


def test_location_redaction_keeps_skills_and_other_lines():
    text = "Asha Verma\nSkills: Docker, CI and Python, AI\nBuilt REST APIs\nAustin, TX"
    anonymized, _ = ResumeAnonymizer.redact_pii(text)
    assert "Austin" not in anonymized
    for kept in ["Docker, CI", "Python, AI", "Built REST APIs"]:
        assert kept in anonymized


def test_location_redaction_tells_microsoft_from_mississippi():
    anonymized, _ = ResumeAnonymizer.redact_pii("Asha Verma\nOxford, MS 38655\nSkills: Java, MS Office and Python, MS SQL Server")
    assert "Oxford" not in anonymized
    assert "Java, MS Office" in anonymized and "Python, MS SQL Server" in anonymized


def test_gemini_never_sees_pii_in_blind_mode(client, fake_gemini):
    r = client.post("/api/screen", data={"resume_text": RESUME, "job_description": "Cloud architect, AWS", "blind_mode": "true"})
    assert r.status_code == 200
    assert len(fake_gemini.prompts) == 2  # extraction + scoring
    extraction_prompt = fake_gemini.prompts[0]
    for item in PII:
        assert item not in extraction_prompt, f"PII leaked to Gemini: {item}"

    body = r.json()
    assert body["is_blind_screened"] is True
    assert body["scoring"]["is_blind_screened"] is True
    assert body["candidate_name"] == "Sarah Jenkins"  # real name re-attached after scoring

    history = client.get("/api/history").json()
    assert history[0]["is_blind_screened"] is True


def test_without_blind_mode_resume_is_sent_unchanged(client, fake_gemini):
    client.post("/api/screen", data={"resume_text": RESUME, "job_description": "Cloud architect, AWS"})
    assert "Sarah Jenkins" in fake_gemini.prompts[0]

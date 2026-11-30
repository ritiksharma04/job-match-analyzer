import pymupdf
from fastapi.testclient import TestClient
import pytest

import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB_PATH", str(tmp_path / "test.db"))
    with TestClient(main.app) as test_client:
        yield test_client


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _mock_result() -> main.AnalysisResult:
    return main.AnalysisResult(
        match_score=85,
        matching_skills=["Python", "FastAPI"],
        missing_skills=["Kubernetes"],
        interview_questions=[
            "How do you structure Pydantic validation in FastAPI?",
            "How would you handle LLM timeouts?",
            "How does your TF-IDF retrieval rank chunks?",
        ],
    )


def test_analyze_text_and_history_limit(client, monkeypatch):
    monkeypatch.setattr(main, "analyze_with_llm", lambda *_: _mock_result())

    for i in range(12):
        resp = client.post(
            "/api/analyze",
            data={
                "resume_text": f"Python FastAPI developer #{i}",
                "job_description": f"Looking for Python backend engineer #{i}",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["match_score"] == 85
        assert len(body["interview_questions"]) == 3

    hist = client.get("/api/history")
    assert hist.status_code == 200
    items = hist.json()
    assert len(items) == 10
    assert items[0]["id"] > items[-1]["id"]


def test_analyze_pdf_and_empty_pdf_error(client, monkeypatch):
    monkeypatch.setattr(main, "analyze_with_llm", lambda *_: _mock_result())

    good_pdf = _make_pdf_bytes("Experience: 3 years Python, FastAPI, SQLite.")
    resp = client.post(
        "/api/analyze",
        data={"job_description": "Python FastAPI engineer"},
        files={"resume_file": ("resume.pdf", good_pdf, "application/pdf")},
    )
    assert resp.status_code == 200

    empty_pdf = _make_pdf_bytes("")
    bad_resp = client.post(
        "/api/analyze",
        data={"job_description": "Python FastAPI engineer"},
        files={"resume_file": ("empty.pdf", empty_pdf, "application/pdf")},
    )
    assert bad_resp.status_code == 400


def test_ask_grounded_and_unmatched(client, monkeypatch):
    monkeypatch.setattr(main, "analyze_with_llm", lambda *_: _mock_result())
    monkeypatch.setattr(
        main,
        "retrieve_semantic_chunks",
        lambda q, chunks: [] if "scuba" in q.lower() else chunks[:1],
    )
    monkeypatch.setattr(main, "answer_with_llm", lambda q, chunks: "3 years of FastAPI experience.")

    analyze_resp = client.post(
        "/api/analyze",
        data={
            "resume_text": "Built REST APIs with Python and FastAPI for 3 years.",
            "job_description": "Backend role",
        },
    )
    analysis_id = analyze_resp.json()["analysis_id"]

    ask_ok = client.post(
        "/api/ask",
        json={"question": "How many years of FastAPI experience?", "analysis_id": analysis_id},
    )
    assert ask_ok.status_code == 200
    assert ask_ok.json()["grounded"] is True
    assert ask_ok.json()["sources_used"] >= 1

    ask_missing = client.post(
        "/api/ask",
        json={"question": "What is their scuba diving certification?", "analysis_id": analysis_id},
    )
    assert ask_missing.status_code == 200
    assert ask_missing.json()["grounded"] is False
    assert ask_missing.json()["sources_used"] == 0


def test_evaluate_answer(client, monkeypatch):
    monkeypatch.setattr(main, "analyze_with_llm", lambda *_: _mock_result())
    monkeypatch.setattr(
        main,
        "evaluate_answer_with_llm",
        lambda *_: main.EvaluateAnswerResponse(
            accuracy_score=88,
            feedback="Clear explanation; mention validation errors explicitly.",
            ideal_answer="I define Pydantic models as response schemas and catch ValidationError.",
        ),
    )

    analyze_resp = client.post(
        "/api/analyze",
        data={"resume_text": "Python FastAPI engineer", "job_description": "Backend role"},
    )
    analysis_id = analyze_resp.json()["analysis_id"]

    eval_resp = client.post(
        "/api/evaluate-answer",
        json={
            "question": "How do you use Pydantic in FastAPI?",
            "user_answer": "I use BaseModel classes for request and response validation.",
            "analysis_id": analysis_id,
        },
    )
    assert eval_resp.status_code == 200
    assert eval_resp.json()["accuracy_score"] == 88
    assert "ideal_answer" in eval_resp.json()

    empty_resp = client.post(
        "/api/evaluate-answer",
        json={"question": "Q", "user_answer": "   ", "analysis_id": analysis_id},
    )
    assert empty_resp.status_code == 400

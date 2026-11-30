from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import os
import sqlite3

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from rag import chunk_text, extract_pdf_text, retrieve_chunks

load_dotenv()

DB_PATH = os.getenv("DB_PATH", "app.db")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


class AnalysisResult(BaseModel):
    match_score: int = Field(ge=0, le=100)
    matching_skills: list[str]
    missing_skills: list[str]
    interview_questions: list[str] = Field(min_length=3, max_length=3)


class AnalyzeResponse(AnalysisResult):
    analysis_id: int
    created_at: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    analysis_id: int | None = None


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    sources_used: int


class EvaluateAnswerRequest(BaseModel):
    question: str = Field(min_length=1)
    user_answer: str = Field(min_length=1)
    analysis_id: int | None = None


class EvaluateAnswerResponse(BaseModel):
    accuracy_score: int = Field(ge=0, le=100)
    feedback: str
    ideal_answer: str


class HistoryItem(BaseModel):
    id: int
    created_at: str
    job_description_preview: str
    result: AnalysisResult


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Access columns by name (row["resume_text"]) instead of index.
    return conn


def init_db() -> None:
    # Single table holds both analysis JSON and raw resume_text for follow-up RAG queries.
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                resume_text TEXT NOT NULL,
                job_description TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()  # Ensure table exists before the first request arrives.
    yield


app = FastAPI(title="Mini Document & Job-Match Analyzer", lifespan=lifespan)


def _get_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured.")
    # 30s timeout prevents hung requests when upstream Gemini is under load.
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30_000))


def analyze_with_llm(resume_text: str, job_description: str) -> AnalysisResult:
    """Send resume + job description to Gemini and return validated AnalysisResult."""
    client = _get_genai_client()
    prompt = (
        "Compare the candidate resume against the job description.\n"
        "Return a realistic match_score (0-100), matching_skills, missing_skills, "
        "and exactly 3 concrete, role-specific interview_questions.\n\n"
        f"RESUME:\n{resume_text}\n\n"
        f"JOB DESCRIPTION:\n{job_description}"
    )
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=AnalysisResult,  # Force Gemini to match Pydantic schema.
                temperature=0.2,
            ),
        )
        return AnalysisResult.model_validate_json(response.text)
    except Exception as exc:
        # 502 signals an upstream Gemini failure rather than a bug in our API.
        raise HTTPException(status_code=502, detail=f"LLM analysis failed: {exc}") from exc


def retrieve_semantic_chunks(question: str, chunks: list[str]) -> list[str]:
    """Embed question and chunks with Gemini to return top semantic matches."""
    client = _get_genai_client()
    try:
        return retrieve_chunks(question, chunks, client=client, top_k=3)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Embedding retrieval failed: {exc}") from exc


def answer_with_llm(question: str, chunks: list[str]) -> str:
    """Answer a question strictly from retrieved resume chunks."""
    client = _get_genai_client()
    context = "\n\n---\n\n".join(chunks)
    prompt = (
        "Answer the question using ONLY the resume excerpts below. "
        "If the excerpts do not contain the answer, reply exactly with: "
        "'This information is not available in the uploaded resume.'\n\n"
        f"EXCERPTS:\n{context}\n\n"
        f"QUESTION: {question}"
    )
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.1),
        )
        return (response.text or "").strip() or "This information is not available in the uploaded resume."
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM Q&A failed: {exc}") from exc


def evaluate_answer_with_llm(
    question: str,
    user_answer: str,
    resume_text: str,
    job_description: str,
) -> EvaluateAnswerResponse:
    """Score the user's interview answer and provide an ideal example answer."""
    client = _get_genai_client()
    prompt = (
        "You are a technical interviewer evaluating a candidate's answer.\n"
        "Score accuracy_score (0-100) based on technical correctness, relevance to the "
        "job description, and alignment with the candidate's resume. Give concise, actionable "
        "feedback, and write a strong ideal_answer showing how a perfect answer sounds.\n\n"
        f"RESUME:\n{resume_text}\n\n"
        f"JOB DESCRIPTION:\n{job_description}\n\n"
        f"INTERVIEW QUESTION:\n{question}\n\n"
        f"CANDIDATE ANSWER:\n{user_answer}"
    )
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=EvaluateAnswerResponse,
                temperature=0.2,
            ),
        )
        return EvaluateAnswerResponse.model_validate_json(response.text)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM evaluation failed: {exc}") from exc


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(
    job_description: str = Form(...),
    resume_text: str | None = Form(None),
    resume_file: UploadFile | None = File(None),
) -> AnalyzeResponse:
    jd = job_description.strip()
    if not jd:
        raise HTTPException(status_code=400, detail="Job description cannot be empty.")

    if resume_file is not None and resume_file.filename:
        pdf_bytes = await resume_file.read()
        try:
            final_resume = extract_pdf_text(pdf_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    elif resume_text and resume_text.strip():
        final_resume = resume_text.strip()
    else:
        raise HTTPException(status_code=400, detail="Provide either a PDF resume or resume text.")

    result = analyze_with_llm(final_resume, jd)
    created_at = datetime.now(timezone.utc).isoformat()

    with get_conn() as conn:
        cursor = conn.execute(
            "INSERT INTO analyses (resume_text, job_description, result_json, created_at) VALUES (?, ?, ?, ?)",
            (final_resume, jd, result.model_dump_json(), created_at),
        )
        analysis_id = cursor.lastrowid

    return AnalyzeResponse(
        analysis_id=analysis_id,
        created_at=created_at,
        **result.model_dump(),
    )


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    with get_conn() as conn:
        if req.analysis_id is not None:
            row = conn.execute(
                "SELECT resume_text FROM analyses WHERE id = ?",
                (req.analysis_id,),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT resume_text FROM analyses ORDER BY id DESC LIMIT 1"
            ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="No uploaded resume found. Run an analysis first.")

    chunks = retrieve_semantic_chunks(question, chunk_text(row["resume_text"]))
    # Skip the LLM call when no chunk meets the similarity threshold.
    if not chunks:
        return AskResponse(
            answer="This information is not available in the uploaded resume.",
            grounded=False,
            sources_used=0,
        )

    answer = answer_with_llm(question, chunks)
    grounded = "not available in the uploaded resume" not in answer.lower()
    return AskResponse(answer=answer, grounded=grounded, sources_used=len(chunks))


@app.post("/api/evaluate-answer", response_model=EvaluateAnswerResponse)
def evaluate_answer(req: EvaluateAnswerRequest) -> EvaluateAnswerResponse:
    question = req.question.strip()
    user_answer = req.user_answer.strip()
    if not question or not user_answer:
        raise HTTPException(status_code=400, detail="Question and answer cannot be empty.")

    with get_conn() as conn:
        if req.analysis_id is not None:
            row = conn.execute(
                "SELECT resume_text, job_description FROM analyses WHERE id = ?",
                (req.analysis_id,),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT resume_text, job_description FROM analyses ORDER BY id DESC LIMIT 1"
            ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="No uploaded resume found. Run an analysis first.")

    return evaluate_answer_with_llm(question, user_answer, row["resume_text"], row["job_description"])


@app.get("/api/history", response_model=list[HistoryItem])
def history() -> list[HistoryItem]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, job_description, result_json, created_at FROM analyses ORDER BY id DESC LIMIT 10"
        ).fetchall()

    items: list[HistoryItem] = []
    for row in rows:
        jd = row["job_description"].strip().replace("\n", " ")
        preview = jd[:100] + ("..." if len(jd) > 100 else "")
        items.append(
            HistoryItem(
                id=row["id"],
                created_at=row["created_at"],
                job_description_preview=preview,
                result=AnalysisResult.model_validate(json.loads(row["result_json"])),
            )
        )
    return items

import os
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Job-Match Analyzer", layout="wide")
st.title("Mini Document & Job-Match Analyzer")

if "current_analysis" not in st.session_state:
    st.session_state.current_analysis = None


def fetch_history() -> list[dict]:
    try:
        resp = requests.get(f"{API_BASE}/api/history", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return []


# Sidebar: latest 10 analyses
with st.sidebar:
    st.header("Recent Analyses")
    history_items = fetch_history()
    if not history_items:
        st.caption("No analyses yet.")
    for item in history_items:
        score = item["result"]["match_score"]
        label = f"#{item['id']} ({score}%) — {item['job_description_preview'][:35]}"
        if st.button(label, key=f"hist_{item['id']}", use_container_width=True):
            st.session_state.current_analysis = {
                "analysis_id": item["id"],
                "created_at": item["created_at"],
                **item["result"],
            }

# Input section
col1, col2 = st.columns(2)
with col1:
    resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
    resume_text = st.text_area("Or Paste Resume Text", height=180)
with col2:
    job_description = st.text_area("Paste Job Description", height=255)

if st.button("Analyze Match", type="primary"):
    if not job_description.strip():
        st.error("Please enter a job description.")
    elif not resume_file and not resume_text.strip():
        st.error("Please upload a PDF or paste resume text.")
    else:
        with st.spinner("Analyzing with Gemini..."):
            files = (
                {"resume_file": (resume_file.name, resume_file.getvalue(), "application/pdf")}
                if resume_file
                else None
            )
            data = {"job_description": job_description, "resume_text": resume_text}
            try:
                resp = requests.post(f"{API_BASE}/api/analyze", data=data, files=files, timeout=40)
                if resp.status_code == 200:
                    st.session_state.current_analysis = resp.json()
                else:
                    st.error(resp.json().get("detail", "Analysis failed."))
            except Exception as exc:
                st.error(f"Could not reach backend: {exc}")

# Results + Follow-up Q&A
analysis = st.session_state.current_analysis
if analysis:
    st.divider()
    st.metric("Match Score", f"{analysis['match_score']}%")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Matching Skills")
        for skill in analysis["matching_skills"]:
            st.write(f"- {skill}")
    with c2:
        st.subheader("Missing Skills")
        for skill in analysis["missing_skills"]:
            st.write(f"- {skill}")

    st.subheader("Interview Questions")
    for idx, q in enumerate(analysis["interview_questions"], start=1):
        st.write(f"{idx}. {q}")

    st.divider()
    st.subheader("Ask a Follow-up Question About This Resume")
    question = st.text_input("Your question")
    if st.button("Ask"):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner("Searching resume..."):
                try:
                    resp = requests.post(
                        f"{API_BASE}/api/ask",
                        json={"question": question, "analysis_id": analysis["analysis_id"]},
                        timeout=30,
                    )
                    if resp.status_code == 200:
                        ans = resp.json()
                        st.write(ans["answer"])
                        st.caption(f"Chunks used: {ans['sources_used']} | Grounded: {ans['grounded']}")
                    else:
                        st.error(resp.json().get("detail", "Failed to answer question."))
                except Exception as exc:
                    st.error(f"Could not reach backend: {exc}")

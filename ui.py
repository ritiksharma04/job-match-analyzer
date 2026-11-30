import html
import os
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Job-Match Analyzer", layout="wide")

# Linear-inspired minimal styling & hide Streamlit's Deploy/3-dot toolbar
st.markdown(
    """
    <style>
      [data-testid="stDeployButton"], [data-testid="stAppDeployButton"], #MainMenu { display: none !important; }
      .block-container { padding-top: 2rem; max-width: 1100px; }
      .ln-card {
        background: #0f1011;
        border: 1px solid #23252a;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
      }
      .ln-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
      .ln-pill {
        font-size: 12px; padding: 3px 10px; border-radius: 999px;
        border: 1px solid #23252a; background: #18191a; color: #d0d6e0;
      }
      .ln-pill.ok { border-color: rgba(39,166,68,0.45); color: #7ee787; }
      .ln-pill.miss { border-color: rgba(245,166,35,0.45); color: #f6c478; }
      @keyframes pulse-dot {
        0%, 80%, 100% { transform: scale(0.6); opacity: 0.35; }
        40% { transform: scale(1.1); opacity: 1; }
      }
      .mini-loader {
        display: flex; align-items: center; gap: 10px;
        padding: 10px 14px; border-radius: 8px;
        background: #0f1011; border: 1px solid #23252a;
        color: #d0d6e0; font-size: 13px; margin: 8px 0;
      }
      .mini-dots span {
        display: inline-block; width: 7px; height: 7px;
        border-radius: 50%; background: #5e6ad2; margin-right: 4px;
        animation: pulse-dot 1.2s infinite ease-in-out;
      }
      .mini-dots span:nth-child(2) { animation-delay: 0.2s; }
      .mini-dots span:nth-child(3) { animation-delay: 0.4s; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Document & Job-Match Analyzer")
st.caption("Compare your resume against any job description, practice interview questions, and query your document.")

for key, default in (("current_analysis", None), ("qa_history", {}), ("eval_results", {})):
    if key not in st.session_state:
        st.session_state[key] = default


def _loader_html(label: str) -> str:
    return (
        f'<div class="mini-loader"><div class="mini-dots"><span></span><span></span><span></span></div>'
        f"<span>{html.escape(label)}</span></div>"
    )


def _ring_html(percent: int, title: str, subtitle: str = "") -> str:
    pct = max(0, min(100, int(percent)))
    r = 34
    c = 2 * 3.14159265 * r
    offset = c * (1 - pct / 100)
    color = "#27a644" if pct >= 75 else ("#5e6ad2" if pct >= 45 else "#f5a623")
    return f"""
    <div class="ln-card" style="display:flex;align-items:center;gap:16px;">
      <svg width="84" height="84" viewBox="0 0 84 84" style="flex-shrink:0;">
        <circle cx="42" cy="42" r="{r}" fill="none" stroke="#23252a" stroke-width="7"/>
        <circle cx="42" cy="42" r="{r}" fill="none" stroke="{color}" stroke-width="7"
                stroke-linecap="round" stroke-dasharray="{c:.2f}" stroke-dashoffset="{offset:.2f}"
                transform="rotate(-90 42 42)"/>
        <text x="42" y="47" text-anchor="middle" fill="#f7f8f8" font-size="16" font-weight="600">{pct}%</text>
      </svg>
      <div>
        <div style="font-size:15px;font-weight:600;color:#f7f8f8;">{html.escape(title)}</div>
        <div style="font-size:12px;color:#8a8f98;margin-top:2px;">{html.escape(subtitle)}</div>
      </div>
    </div>
    """


def _pills_html(items: list[str], cls: str) -> str:
    if not items:
        return '<span style="color:#8a8f98;font-size:13px;">None</span>'
    tags = "".join(f'<span class="ln-pill {cls}">{html.escape(item)}</span>' for item in items)
    return f'<div class="ln-pills">{tags}</div>'


def _error_detail(resp: requests.Response, fallback: str) -> str:
    if "application/json" in resp.headers.get("content-type", ""):
        return resp.json().get("detail", fallback)
    return resp.text or fallback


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
        label = f"#{item['id']} ({score}%) — {item['job_description_preview'][:32]}"
        if st.button(label, key=f"hist_{item['id']}", use_container_width=True):
            st.session_state.current_analysis = {
                "analysis_id": item["id"],
                "created_at": item["created_at"],
                **item["result"],
            }

# Input section: explicit source toggle avoids stale PDF overriding pasted text
source = st.radio("Resume Source", ["Upload PDF", "Paste Text"], horizontal=True)

with st.form("analyze_form"):
    col1, col2 = st.columns(2)
    with col1:
        resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"]) if source == "Upload PDF" else None
        resume_text = st.text_area("Paste Resume Text", height=220) if source == "Paste Text" else ""
    with col2:
        job_description = st.text_area("Paste Job Description", height=220)
    submitted = st.form_submit_button("Analyze Match", type="primary")

if submitted:
    if not job_description.strip():
        st.error("Please enter a job description.")
    elif source == "Upload PDF" and not resume_file:
        st.error("Please upload a PDF resume.")
    elif source == "Paste Text" and not resume_text.strip():
        st.error("Please paste your resume text.")
    else:
        loader = st.empty()
        loader.markdown(_loader_html("Analyzing resume against job description..."), unsafe_allow_html=True)
        files = (
            {"resume_file": (resume_file.name, resume_file.getvalue(), "application/pdf")}
            if resume_file
            else None
        )
        data = {"job_description": job_description, "resume_text": resume_text}
        try:
            resp = requests.post(f"{API_BASE}/api/analyze", data=data, files=files, timeout=40)
            loader.empty()
            if resp.status_code == 200:
                st.session_state.current_analysis = resp.json()
                st.rerun()
            else:
                st.error(_error_detail(resp, "Analysis failed."))
        except Exception as exc:
            loader.empty()
            st.error(f"Could not reach backend: {exc}")

# Results + Practice Interview Questions + Document Q&A
analysis = st.session_state.current_analysis
if analysis:
    aid = analysis["analysis_id"]
    score = analysis["match_score"]
    tier = "Strong Match" if score >= 75 else ("Partial Match" if score >= 45 else "Low Match")

    st.divider()
    st.markdown(_ring_html(score, f"Match Score — {tier}", f"Analysis #{aid}"), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f'<div class="ln-card"><strong>Matching Skills</strong>{_pills_html(analysis["matching_skills"], "ok")}</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="ln-card"><strong>Missing Skills</strong>{_pills_html(analysis["missing_skills"], "miss")}</div>',
            unsafe_allow_html=True,
        )

    st.subheader("Interview Questions (Practice & Check Accuracy)")
    for idx, q in enumerate(analysis["interview_questions"], start=1):
        with st.container():
            st.markdown(f"**{idx}. {q}**")
            with st.form(f"eval_form_{aid}_{idx}"):
                user_ans = st.text_area("Your answer", key=f"ans_input_{aid}_{idx}", height=90, label_visibility="collapsed", placeholder="Type your answer here to check accuracy and see an ideal answer...")
                check_btn = st.form_submit_button("Check Answer")

            if check_btn:
                if not user_ans.strip():
                    st.warning("Write an answer first.")
                else:
                    loader = st.empty()
                    loader.markdown(_loader_html("Evaluating your answer..."), unsafe_allow_html=True)
                    try:
                        resp = requests.post(
                            f"{API_BASE}/api/evaluate-answer",
                            json={"question": q, "user_answer": user_ans, "analysis_id": aid},
                            timeout=30,
                        )
                        loader.empty()
                        if resp.status_code == 200:
                            st.session_state.eval_results[f"{aid}_{idx}"] = resp.json()
                        else:
                            st.error(_error_detail(resp, "Evaluation failed."))
                    except Exception as exc:
                        loader.empty()
                        st.error(f"Could not reach backend: {exc}")

            ev = st.session_state.eval_results.get(f"{aid}_{idx}")
            if ev:
                st.markdown(
                    _ring_html(ev["accuracy_score"], "Answer Accuracy", ev["feedback"]),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="ln-card"><strong style="color:#828fff;">Perfect Answer Example</strong>'
                    f'<div style="font-size:13px;color:#d0d6e0;margin-top:6px;">{html.escape(ev["ideal_answer"])}</div></div>',
                    unsafe_allow_html=True,
                )

    st.divider()
    st.subheader("Ask a Follow-up Question About This Resume")
    with st.form(f"ask_form_{aid}"):
        question = st.text_input("Your question", placeholder="e.g., How many years of Python experience does the candidate have?")
        asked = st.form_submit_button("Ask")

    if asked:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            loader = st.empty()
            loader.markdown(_loader_html("Searching resume chunks..."), unsafe_allow_html=True)
            try:
                resp = requests.post(
                    f"{API_BASE}/api/ask",
                    json={"question": question, "analysis_id": aid},
                    timeout=30,
                )
                loader.empty()
                if resp.status_code == 200:
                    ans = resp.json()
                    st.session_state.qa_history.setdefault(aid, []).append((question, ans))
                else:
                    st.error(_error_detail(resp, "Failed to answer question."))
            except Exception as exc:
                loader.empty()
                st.error(f"Could not reach backend: {exc}")

    for q_text, ans in reversed(st.session_state.qa_history.get(aid, [])):
        st.markdown(
            f'<div class="ln-card"><div style="font-size:13px;color:#8a8f98;">Q: {html.escape(q_text)}</div>'
            f'<div style="font-size:14px;color:#f7f8f8;margin-top:6px;">{html.escape(ans["answer"])}</div>'
            f'<div style="font-size:11px;color:#62666d;margin-top:6px;">Chunks used: {ans["sources_used"]} · Grounded: {ans["grounded"]}</div></div>',
            unsafe_allow_html=True,
        )

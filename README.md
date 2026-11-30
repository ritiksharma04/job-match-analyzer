# Mini Document & Job-Match Analyzer

Analyze how well a resume (PDF or text) matches a job description using FastAPI, Gemini, basic TF-IDF RAG, SQLite, and Streamlit.

## Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables:
   ```bash
   cp .env.example .env
   # Add your GEMINI_API_KEY in .env
   ```

## Run Locally

Terminal 1 (FastAPI backend):
```bash
uvicorn main:app --reload --port 8000
```

Terminal 2 (Streamlit frontend):
```bash
streamlit run ui.py
```

## Run Tests

```bash
python -m pytest -v
```

## Deploy on Render

- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `bash start.sh`
- **Environment Variable:** `GEMINI_API_KEY`

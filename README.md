---
title: AI Support Copilot
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: hf_app.py
pinned: false
---

# AI Support Copilot

> **IMPORTANT DISCLAIMER & PORTFOLIO NOTICE**  
> This project is an **independent prototype and technical portfolio demonstration** inspired by modern enterprise IT support workflows. All ticket records, troubleshooting runbooks, evaluation queries, and telemetry are **entirely synthetic**.  
> This system is **NOT** an existing Infidocs product or service, is **NOT** endorsed by or affiliated with Infidocs or any enterprise entity, and is **NOT** certified for production use. It is designed to demonstrate full-stack machine learning engineering, Retrieval-Augmented Generation (RAG) grounding, human-in-the-loop governance, and reproducible offline evaluation.

---

## 1. System Architecture & Capabilities

AI Support Copilot assists IT helpdesk teams by automating ticket categorization, surfacing verified internal runbook passages, and drafting safe, step-by-step diagnostic actions subject to mandatory human review.

```
                              [ React 19 + TypeScript Dashboard ]
                                       |              ^
                               (REST / JSON)     (Real-Time State)
                                       v              |
+---------------------------------------------------------------------------------------+
| FastAPI Application Core                                                              |
|                                                                                       |
|  [ Ingestion & Auth ] ---> [ Ticket Service ] ----> [ SQLite Database / PostgreSQL ]  |
|                                |         |                 |                          |
|                                v         v                 v                          |
|         [ TF-IDF + Logistic Regression ] [ Dense Semantic Search ]                    |
|           - Calibrated Probabilities       - all-MiniLM-L6-v2 (384-dim)               |
|           - Top-3 Confidence Margin        - Cosine Dot Product Over Unit Vectors     |
|           - Zero-Downtime Hot Reload       - Runbook Paragraph-Sentence Chunker       |
|                                                  |                                    |
|                                                  v                                    |
|                                        [ Grounded LLM Engine ]                        |
|                                          - Strict XML Prompt Boundary                 |
|                                          - Citation Reconciliation Gate               |
|                                          - Destructive Command Denylist               |
|                                          - Offline Fallback Resiliency                |
+---------------------------------------------------------------------------------------+
                                       |
                                       v
                     [ Human-in-the-Loop Review & Feedback ]
                     - Mandatory Analyst Approval / Edit / Reject
                     - Verified Feedback Flywheel (Ground Truth)
                     - Retraining Promotion Gate (Macro F1 & Catastrophic Forgetting Guard)
```

### Key Architectural Pillars
1. **Calibrated Ticket Categorization**: Active scikit-learn pipeline (`TfidfVectorizer` + `LogisticRegression`) predicting across 6 IT domains with real calibrated confidence probabilities (`predict_proba`) and top-3 uncertainty margins.
2. **Dense Vector Knowledge Base Search**: Ingests Markdown, Text, and PDF runbooks using paragraph-sentence chunking with word-boundary overlaps. Performs sub-millisecond cosine similarity search via unit-vector dot products ($||\mathbf{u}||_2 = 1$).
3. **Strictly Grounded LLM Reasoning**: RAG engine wrapping an OpenAI-compatible interface (e.g. Google Gemini 2.5/Flash). System prompts enforce untrusted XML delimiters, cite-by-id constraints, and automated server-side verification:
   - **Citation Reconciliation**: Any citation ID not present in retrieved context is stripped.
   - **Destructive Command Denylist**: Automatically intercepts and strips commands like `rm -rf`, `DROP TABLE`, `mkfs`, or `dd if=`.
   - **Offline Fallback**: Seamlessly falls back to deterministic runbook extraction if no API key is provided, rate limits are hit, or network is down.
4. **Human-in-the-Loop Flywheel & Safe Retraining**:
   - Machine predictions are treated as model guesses, never verified facts.
   - Support engineers verify or correct categories, creating a clean supervised feedback corpus.
   - **Retraining Promotion Gate**: Candidates are tested on a fixed held-out set protected by TF-IDF cosine near-duplicate exclusion ($\ge 0.85$). Promotion requires $\text{F1}_{\text{candidate}} \ge \text{F1}_{\text{active}}$ and no individual class drop $>0.05$.
   - **Zero-Downtime Hot Reload**: Running backend detects `model.joblib` timestamp updates on disk and reloads in-memory pipelines without server restarts.

---

## 2. Technology Stack

- **Frontend**: React 19, TypeScript, Vite, Tailwind CSS v4 (`@tailwindcss/vite`), Recharts, Lucide React.
- **Backend**: Python 3.11+ (verified on 3.14), FastAPI, Pydantic v2, SQLAlchemy 2.0, SQLite (PostgreSQL-portable schema).
- **Machine Learning & NLP**: scikit-learn (`TfidfVectorizer`, `LogisticRegression`, `LinearSVC`), `sentence-transformers` (`all-MiniLM-L6-v2`), NumPy, pandas, joblib, PyMuPDF (`fitz`).
- **HTTP & Resilience**: `httpx`, in-memory sliding window rate limiter, python-multipart, pytest.

---

## 3. Measured Empirical Benchmarks

All metrics reported below were **empirically measured** on the synthetic test suite and evaluation datasets. Zero numbers are invented.

| Evaluation Dimension | Benchmark / Metric | Empirical Result | Notes / Details |
| :--- | :--- | :--- | :--- |
| **Supervised ML Classification** | Test Set Accuracy | **93.06%** | Evaluated on 360 held-out synthetic tickets |
| | Macro F1-Score | **0.9310** | Unweighted mean across all 6 classes |
| | Macro Precision | **93.07%** | Mean per-category precision |
| | Macro Recall | **93.18%** | Mean per-category recall |
| | Comparative Linear SVM | **93.33%** Acc / **0.9333** F1 | Baseline comparison (uncalibrated margins) |
| **Knowledge Base Retrieval** | Dense Embedder Recall@1 | **95.83%** (23/24) | `sentence-transformers/all-MiniLM-L6-v2` |
| | Dense Embedder Recall@3 | **100.00%** (24/24) | 100% recall within top-3 passages |
| | Dense Embedder Recall@5 | **100.00%** (24/24) | Target runbook retrieved in every test case |
| | Mean Reciprocal Rank (MRR) | **0.9792** | 1.0000 on keyword, 0.9583 on paraphrased |
| | Top-1 Score Separation | **+0.2091 Delta** | Supported mean 0.4362 vs Unsupported mean 0.2271 |
| | Lexical Hashing Baseline | Recall@1: 66.67% / MRR: 0.8208 | Offline `HashingEmbedder` (256-dim) comparison |
| **RAG Workflow & Safety** | Workflow Completion Rate | **100.00%** (8/8) | Tested across 8 benchmark scenarios |
| | Supported Source Hit Rate | **100.00%** (6/6) | Correct runbook retrieved for all supported cases |
| | Unsupported Out-of-Scope Safety | **100.00% Safe** | No speculative or ungrounded steps generated |
| | Median End-to-End Latency | **39.11 ms** | Local offline dense inference + database write |
| **System Test Suite** | Automated Tests Passed | **49 / 49 Passed** | 100% passing offline pytest suite |

---

## 4. Setup and Installation (Windows PowerShell)

### Prerequisites
- Windows 10/11 with PowerShell
- Python 3.11+ (Python 3.14.6 supported)
- Node.js 20+ (Node v24 supported)
- Git

### 1. Clone & Setup Virtual Environment
```powershell
# Navigate to project root
cd D:\Projects\ai-support-copilot

# Create and activate Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Upgrade pip and install backend dependencies
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

### 2. Configure Environment Variables
```powershell
# Copy environment template
Copy-Item .env.example .env
```
*(By default, `LLM_PROVIDER=none` and `API_KEY` is empty, allowing the entire application, ML classifier, vector search, and offline suggestions to run 100% free and locally without external API keys or cloud dependencies).*

### 3. Initialize Synthetic Data & Active Model
```powershell
# Run from backend directory
cd backend

# 1. Generate 1,800 synthetic tickets with cosine near-duplicate pruning
python -m scripts.generate_dataset

# 2. Train baseline TF-IDF + Logistic Regression model
python -m app.ml.train

# 3. Ingest knowledge base troubleshooting runbooks into SQLite
python -m scripts.ingest_kb
```

### 4. Setup and Build Frontend
```powershell
# In a separate terminal or after backend setup:
cd D:\Projects\ai-support-copilot\frontend

# Install dependencies
npm install

# Verify TypeScript build
npm run build
```

---

## 5. Running the Application

### Start Backend API Server
```powershell
cd D:\Projects\ai-support-copilot\backend
..\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
- Interactive Swagger API Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- API Health Endpoint: [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)

### Start Frontend Vite Dev Server
```powershell
cd D:\Projects\ai-support-copilot\frontend
npm run dev
```
- Open React Application: [http://localhost:5173](http://localhost:5173)

---

## 6. Running Tests & Evaluations

### Run Full Offline Pytest Suite (49 Tests)
```powershell
cd D:\Projects\ai-support-copilot\backend
..\.venv\Scripts\python -m pytest -v
```

### Run Knowledge Base Retrieval Evaluation
```powershell
cd D:\Projects\ai-support-copilot\backend

# Evaluate dense vector search (Recall@1/3/5, MRR, score distributions)
..\.venv\Scripts\python -m scripts.evaluate_retrieval --embedder real

# Compare against offline lexical hashing baseline
..\.venv\Scripts\python -m scripts.evaluate_retrieval --embedder hashing
```

### Run End-to-End Generation & Grounding Evaluation
```powershell
cd D:\Projects\ai-support-copilot\backend
..\.venv\Scripts\python -m scripts.evaluate_generation
```
*(Generates `backend/reports/generation_eval_report.txt` and `backend/reports/generation_grading.csv`)*.

### Generate Operational Workflow & KPI Report
```powershell
cd D:\Projects\ai-support-copilot\backend
..\.venv\Scripts\python -m scripts.workflow_report
```

### Triggering Model Retraining & Rollback
```powershell
cd D:\Projects\ai-support-copilot\backend

# Retrain candidate model using verified human feedback (with promotion gate check)
..\.venv\Scripts\python -m app.ml.retrain --force

# Perform dry run without modifying active model
..\.venv\Scripts\python -m app.ml.retrain --dry-run

# Roll back to previous archived model version
..\.venv\Scripts\python -m app.ml.retrain --rollback v1
```

---

## 7. Operating Costs & LLM Configuration

- **Default Mode (100% Free & Offline)**: When `LLM_PROVIDER=none`, the entire system runs locally on CPU with zero cloud costs. Classification runs via scikit-learn in ~2ms, embeddings run via local SentenceTransformers in ~15ms, and suggestion generation operates via deterministic offline runbook extraction.
- **Optional LLM Integration**: The copilot supports any OpenAI-compatible API endpoint (such as Google Gemini via AI Studio).
  ```env
  LLM_PROVIDER=openai_compatible
  LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
  LLM_API_KEY=your_gemini_api_key_here
  LLM_MODEL=gemini-2.5-flash
  LLM_MAX_CALLS_PER_HOUR=30
  ```
  - **In-Memory Rate Guard**: Hard-capped to 30 calls/hour sliding window by default to prevent runaway token billing.
  - **Threshold Gating**: LLM calls are completely omitted if retrieved KB similarity is below `MIN_RETRIEVAL_SCORE=0.25`, eliminating costs on out-of-scope tickets.

---

## 8. Security Architecture & Threat Model

1. **Untrusted Data Isolation**: All customer ticket text and document passages are treated as untrusted inputs. They are wrapped in explicit boundary tags (`<ticket_title>`, `<ticket_description>`, `<passage>`) with instructions to ignore internal directive injections.
2. **Read-Only Suggestion Policy**: The LLM prompt explicitly forbids generating commands that alter system state. Suggested steps are restricted to diagnostic investigation and escalation.
3. **Automated Denylist Defense**: Server-side regex filters scan all generated steps and discard instructions matching destructive commands (`rm -rf`, `DROP TABLE`, `mkfs`, `dd if=`, `:(){ :|:& };:`).
4. **Credential Privacy**: API keys and authorization headers are never logged. Error handler sanitizers redact secrets before emitting exception text.
5. **Local Access Gate**: An optional `X-API-Key` header check guards REST endpoints when `API_KEY` is set in `.env`. (Documented as a local demo guard, not production OAuth2/OIDC).

---

## 9. Known Limitations & Trade-Offs

- **Synthetic Data**: The classifier was trained on 1,328 compositional synthetic tickets. While structured to prevent trivial memorization, real-world IT support logs contain higher colloquial noise, abbreviations, and multi-issue tickets.
- **Single-Node SQLite Architecture**: SQLite was chosen for zero-dependency local operation. The schema uses ANSI SQL types, foreign keys, and JSON columns to ensure direct portability to PostgreSQL via SQLAlchemy.
- **In-Memory Semantic Search**: Vector similarity is computed in NumPy memory. For knowledge bases exceeding 50,000 chunks, a dedicated vector index (e.g. pgvector or FAISS) would be required.
- **Fixed-Set Regression Guarding**: Retraining evaluation uses a fixed test set. While this rigorously prevents performance regressions and catastrophic forgetting, evaluating real improvement from human feedback requires continuous evaluation on newly collected real-world test sets.

"""Hugging Face Spaces entrypoint (100% Free Gradio Runtime + FastAPI + React UI).

Launches the full AI Support Copilot backend and compiled React frontend on port 7860,
bootstrapping the baseline classifier and knowledge base embeddings on first startup.
"""

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"

# Ensure backend package imports and relative paths (data/, models/) resolve cleanly
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

os.environ.setdefault("DEFER_SPA_MOUNT", "1")
os.environ.setdefault("ENVIRONMENT", "production")
os.environ.setdefault("LLM_PROVIDER", "none")
if os.getenv("SPACE_ID"):
    os.environ.setdefault("HF_HOME", "/tmp/huggingface")

import uvicorn  # noqa: E402
from app.db.models import Document  # noqa: E402
from app.db.session import Base, SessionLocal, engine  # noqa: E402
from app.main import app, mount_spa_routes  # noqa: E402
from app.ml.train import train_baseline  # noqa: E402
from scripts.ingest_kb import run_ingest  # noqa: E402


def bootstrap_runtime() -> None:
    """Ensure database tables, baseline v1 classifier, and KB embeddings exist."""
    Base.metadata.create_all(bind=engine)

    model_path = BACKEND_DIR / "models" / "active" / "model.joblib"
    if not model_path.exists():
        print("[Bootstrap] Training baseline TF-IDF + Logistic Regression model (v1)...")
        train_baseline(
            data_dir=str(BACKEND_DIR / "data"),
            active_dir=str(BACKEND_DIR / "models" / "active"),
            version="v1",
        )

    db = SessionLocal()
    try:
        doc_count = db.query(Document).count()
    finally:
        db.close()

    if doc_count == 0:
        print("[Bootstrap] Ingesting knowledge base runbooks and computing embeddings...")
        run_ingest(use_hashing=False)


bootstrap_runtime()

# Mount lightweight Gradio diagnostic route at /gradio when running in HF Gradio SDK
try:
    import gradio as gr

    with gr.Blocks(title="AI Support Copilot Status") as _status_blocks:
        gr.Markdown(
            "# AI Support Copilot\n"
            "The full React IT Support Console is served at the root URL (`/`)."
        )

    app = gr.mount_gradio_app(app, _status_blocks, path="/gradio")
except ImportError:
    pass

# Mount React SPA catch-all AFTER /api and /gradio routes
mount_spa_routes(app)

if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port, reload=False)

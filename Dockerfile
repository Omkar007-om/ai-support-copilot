# ==============================================================================
# Stage 1: Build React + TypeScript + Vite Frontend
# ==============================================================================
FROM node:20-alpine AS frontend-builder

WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

# ==============================================================================
# Stage 2: Python Backend + ML + Static Frontend Runtime (Hugging Face Spaces)
# ==============================================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    ENVIRONMENT=production \
    HOST=0.0.0.0 \
    PORT=7860 \
    LLM_PROVIDER=none \
    FRONTEND_DIST_DIR=/app/frontend/dist

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/* && \
    useradd -m -u 1000 user

WORKDIR /app/backend

# Install CPU-only PyTorch first to avoid ~2.5 GB CUDA downloads in cloud containers
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy backend code and compiled frontend bundle
COPY backend/ /app/backend/
COPY --from=frontend-builder /app/frontend/dist /app/frontend/dist

# Bootstrap baseline ML classifier and pre-index knowledge base runbooks offline
RUN python -m app.ml.train && \
    python -m scripts.ingest_kb

# Ensure non-root user (UID 1000, required by Hugging Face Spaces) owns app & HF cache
RUN mkdir -p /home/user/.cache /app/backend/data /app/backend/models && \
    chown -R user:user /app /home/user

USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]

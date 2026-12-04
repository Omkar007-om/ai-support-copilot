"""FastAPI application entrypoint for AI Support Copilot."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import settings
from app.db.session import Base, engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan context for startup and shutdown routines."""
    # Create SQLite database tables if they do not exist
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="AI Support Copilot API",
    description="Independent prototype inspired by enterprise IT support workflows. All data synthetic.",
    version="0.1.0",
    lifespan=lifespan,
)

# Configure Cross-Origin Resource Sharing (CORS) for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routes
app.include_router(router)


def _resolve_frontend_dist() -> Path:
    """Resolve the built React frontend bundle directory."""
    env_dir = os.getenv("FRONTEND_DIST_DIR")
    if env_dir:
        return Path(env_dir).resolve()

    repo_root = Path(__file__).resolve().parents[2]
    frontend_dist = (repo_root / "frontend" / "dist").resolve()
    if (frontend_dist / "index.html").is_file():
        return frontend_dist

    return (repo_root / "backend" / "static_dist").resolve()


_FRONTEND_DIST = _resolve_frontend_dist()
_INDEX_HTML = _FRONTEND_DIST / "index.html"
_spa_mounted = False


def mount_spa_routes(target_app: FastAPI) -> None:
    """Mount compiled React assets and SPA fallback routes on target_app."""
    global _spa_mounted
    if _spa_mounted or not _INDEX_HTML.is_file():
        return

    assets_dir = _FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        target_app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @target_app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        """Serve static frontend assets or fall back to index.html for client-side routing."""
        if (
            full_path == "api"
            or full_path.startswith("api/")
            or full_path == "gradio"
            or full_path.startswith("gradio/")
        ):
            raise HTTPException(status_code=404, detail="Not Found")

        if full_path:
            candidate = (_FRONTEND_DIST / full_path).resolve()
            if candidate.is_relative_to(_FRONTEND_DIST) and candidate.is_file():
                return FileResponse(str(candidate))

        return FileResponse(str(_INDEX_HTML))

    _spa_mounted = True


if os.getenv("DEFER_SPA_MOUNT") != "1":
    mount_spa_routes(app)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True,
    )

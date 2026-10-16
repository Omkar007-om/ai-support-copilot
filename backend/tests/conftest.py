"""Pytest configuration and shared fixtures for AI Support Copilot test suite."""

from typing import Generator
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.deps import get_db, get_embedder
from app.db.models import Base
from app.llm.providers import call_limiter
from app.main import app
from app.retrieval.embedder import HashingEmbedder

# Shared in-memory SQLite database using StaticPool
# Ensures all threads share the identical memory space and zero network/disk dependencies
test_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


@pytest.fixture(autouse=True)
def setup_test_database():
    """Create fresh tables before every test and drop them on teardown."""
    Base.metadata.create_all(bind=test_engine)
    call_limiter.reset()
    yield
    Base.metadata.drop_all(bind=test_engine)
    call_limiter.reset()


def override_get_db() -> Generator[Session, None, None]:
    """Provide transactional session to in-memory test database."""
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


# Configure global dependency overrides for tests (zero model downloads, isolated memory db)
app.dependency_overrides[get_db] = override_get_db
app.dependency_overrides[get_embedder] = lambda: HashingEmbedder()


@pytest.fixture
def client():
    """Shared FastAPI TestClient fixture."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def db_session() -> Generator[Session, None, None]:
    """Direct database session fixture for test setup and verification."""
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def offline_embedder() -> HashingEmbedder:
    """Offline lexical embedder fixture requiring zero downloads."""
    return HashingEmbedder()

import os

TEST_DB_URL = "postgresql+asyncpg://postgres:newpassword123@localhost:5432/job_matcher_test"
os.environ["DATABASE_URL"] = TEST_DB_URL

import pytest
import pytest_asyncio
import asyncio
from httpx import AsyncClient, ASGITransport
import shutil
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from reportlab.pdfgen import canvas

from app.config import settings
settings.database_url = TEST_DB_URL

from app.main import app
from app.db.session import Base
from app.engine.retrieval import faiss_manager

@pytest_asyncio.fixture(scope="session")
def event_loop():
    loop = asyncio.get_event_loop_policy().new_event_loop()
    asyncio.set_event_loop(loop)
    yield loop
    loop.close()
    asyncio.set_event_loop(None)

@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_test_db():
    # Setup test database schema
    engine = create_async_engine(TEST_DB_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()

@pytest.fixture(scope="session", autouse=True)
def setup_faiss():
    # Use a test path for FAISS
    test_faiss_path = "./volumes/faiss/test_index.bin"
    settings.faiss_index_path = test_faiss_path
    
    # We clear it if it exists
    if os.path.exists(test_faiss_path):
        os.remove(test_faiss_path)
    
    faiss_manager.index_path = test_faiss_path
    faiss_manager.load()
    
    # Load embedding model explicitly for tests since ASGITransport doesn't trigger lifespan
    from app.engine.embeddings import EmbeddingService
    embedding_service = EmbeddingService()
    embedding_service.load_model(settings.embedding_model_name)
    
    yield
    if os.path.exists(test_faiss_path):
        os.remove(test_faiss_path)

@pytest_asyncio.fixture
async def client():
    # Ensure app state has semaphore even if lifespan doesn't run in some test environments
    if not hasattr(app.state, "ingestion_semaphore"):
        app.state.ingestion_semaphore = asyncio.Semaphore(settings.max_concurrent_ingestions)
    
    async with AsyncClient(app=app, base_url="http://test") as ac:
        yield ac

@pytest.fixture
def sample_pdf_path():
    import uuid
    path = f"tests/fixtures/sample_resume_{uuid.uuid4().hex[:6]}.pdf"
    os.makedirs("tests/fixtures", exist_ok=True)
    c = canvas.Canvas(path)
    c.drawString(100, 800, "John Doe")
    c.drawString(100, 780, f"johndoe_{uuid.uuid4().hex[:6]}@example.com")
    c.drawString(100, 760, "Skills: Python, React, SQL")
    c.drawString(100, 740, "Experience: 5 years of software engineering")
    c.drawString(100, 720, "Education: BS in Computer Science")
    c.save()
    yield path
    if os.path.exists(path):
        os.remove(path)

@pytest.fixture(scope="session")
def corrupted_pdf_path():
    path = "tests/fixtures/corrupted.pdf"
    os.makedirs("tests/fixtures", exist_ok=True)
    with open(path, "w") as f:
        f.write("Not a real PDF file")
    yield path

@pytest_asyncio.fixture
async def db_session():
    engine = create_async_engine(TEST_DB_URL)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        yield session
    await engine.dispose()

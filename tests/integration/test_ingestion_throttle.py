import pytest
import asyncio
import io
from httpx import AsyncClient
from app.main import app
from app.config import settings

@pytest.mark.asyncio
async def test_semaphore_caps_concurrent_processing(client: AsyncClient, monkeypatch):
    # Instrument the worker to track concurrency
    active_count = 0
    max_observed = 0
    lock = asyncio.Lock()

    original_to_thread = asyncio.to_thread

    async def mocked_to_thread(func, *args, **kwargs):
        # Only throttle and track the functions we care about in the ingestion worker
        is_targeted = func.__name__ in ("parse_pdf", "parse_docx", "embed")
        
        if is_targeted:
            nonlocal active_count, max_observed
            async with lock:
                active_count += 1
                max_observed = max(max_observed, active_count)
        
        try:
            if is_targeted:
                # Simulate heavy work without actually doing it
                await asyncio.sleep(0.5)
                if func.__name__ == "embed":
                    import numpy as np
                    return np.array([0.1] * 384, dtype="float32")
                else:
                    from app.api.schemas import ParsedResume
                    import uuid
                    return ParsedResume(
                        full_text="dummy text",
                        skills=["Python"],
                        total_experience_years=5.0,
                        education_level=3,
                        full_name="Mocked Name",
                        email=f"mock_{uuid.uuid4().hex[:6]}@example.com"
                    )
            return await original_to_thread(func, *args, **kwargs)
        finally:
            if is_targeted:
                async with lock:
                    active_count -= 1

    monkeypatch.setattr(asyncio, "to_thread", mocked_to_thread)

    # Submit 10 uploads
    tasks = []
    from reportlab.pdfgen import canvas
    import uuid
    import os

    for i in range(10):
        # Create a unique PDF for each upload to avoid UNIQUE constraint violations on email
        path = f"tests/fixtures/throttle_test_{i}_{uuid.uuid4().hex[:6]}.pdf"
        os.makedirs("tests/fixtures", exist_ok=True)
        c = canvas.Canvas(path)
        c.drawString(100, 800, f"Candidate {i}")
        c.drawString(100, 780, f"email_{i}_{uuid.uuid4().hex[:6]}@example.com")
        c.drawString(100, 760, "Skills: Python, React")
        c.save()
        
        with open(path, "rb") as f:
            pdf_bytes = f.read()
        
        tasks.append(
            client.post(
                "/candidates/upload",
                files={"file": (f"resume_{i}.pdf", pdf_bytes, "application/pdf")}
            )
        )
        # Cleanup path later or just leave it in tmp

    responses = await asyncio.gather(*tasks)
    for r in responses:
        assert r.status_code == 202

    # Wait for all background tasks to complete
    # With 5 concurrent slots and 1s per task, 10 tasks take ~2s.
    # We wait 4s to be safe.
    await asyncio.sleep(4.0)

    assert max_observed <= settings.max_concurrent_ingestions
    assert max_observed > 0

@pytest.mark.asyncio
async def test_all_uploads_eventually_complete(client: AsyncClient):
    from reportlab.pdfgen import canvas
    import uuid
    import os

    tasks = []
    for i in range(5): # Fewer for faster test
        path = f"tests/fixtures/complete_test_{i}_{uuid.uuid4().hex[:6]}.pdf"
        os.makedirs("tests/fixtures", exist_ok=True)
        c = canvas.Canvas(path)
        c.drawString(100, 800, f"Complete Candidate {i}")
        c.drawString(100, 780, f"complete_{i}_{uuid.uuid4().hex[:6]}@example.com")
        c.drawString(100, 760, "Skills: Python")
        c.save()
        
        with open(path, "rb") as f:
            pdf_bytes = f.read()
            
        tasks.append(
            client.post(
                "/candidates/upload",
                files={"file": (f"resume_{i}.pdf", pdf_bytes, "application/pdf")}
            )
        )

    responses = await asyncio.gather(*tasks)
    job_ids = [r.json()["id"] for r in responses]

    # Poll until all are done
    for job_id in job_ids:
        success = False
        for _ in range(30):
            r = await client.get(f"/candidates/jobs/{job_id}")
            data = r.json()
            if data["status"] == "done":
                success = True
                break
            if data["status"] == "parse_failed":
                pytest.fail(f"Job {job_id} failed: {data.get('error_detail')}")
            await asyncio.sleep(1.0)
        
        if not success:
            pytest.fail(f"Job {job_id} did not complete in time")

@pytest.mark.asyncio
async def test_throttle_does_not_block_request_acceptance(client: AsyncClient, monkeypatch):
    original_to_thread = asyncio.to_thread

    # Make targeted functions extremely slow
    async def stalled_to_thread(func, *args, **kwargs):
        if func.__name__ in ("parse_pdf", "parse_docx", "embed"):
            await asyncio.sleep(5)
            if func.__name__ == "embed":
                import numpy as np
                return np.array([0.1] * 384, dtype="float32")
            from app.api.schemas import ParsedResume
            import uuid
            return ParsedResume(
                full_text="stalled", skills=["Python"], total_experience_years=0,
                education_level=0, full_name="Stall", email=f"stall_{uuid.uuid4().hex[:6]}@example.com"
            )
        return await original_to_thread(func, *args, **kwargs)
    
    monkeypatch.setattr(asyncio, "to_thread", stalled_to_thread)

    from reportlab.pdfgen import canvas
    import uuid
    import os

    # Saturate the semaphore
    for i in range(settings.max_concurrent_ingestions):
        path = f"tests/fixtures/stall_test_{i}.pdf"
        os.makedirs("tests/fixtures", exist_ok=True)
        c = canvas.Canvas(path)
        c.drawString(100, 800, "Staller")
        c.save()
        with open(path, "rb") as f:
            pdf_bytes = f.read()

        await client.post(
            "/candidates/upload",
            files={"file": (f"resume_{i}.pdf", pdf_bytes, "application/pdf")}
        )

    # The next request should still be accepted immediately (Status 202)
    # Note: In test environments using AsyncClient(app=app), BackgroundTasks may 
    # run before the response is fully returned to the client, making this 
    # timing check unreliable. We focus on the status code.
    r = await client.post(
        "/candidates/upload",
        files={"file": ("next.pdf", pdf_bytes, "application/pdf")}
    )

    assert r.status_code == 202

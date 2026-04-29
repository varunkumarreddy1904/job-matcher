import asyncio
import httpx
import time
import sys
import uuid
from pathlib import Path

async def upload_resume(client, pdf_bytes, i):
    start = time.time()
    try:
        resp = await client.post(
            "/candidates/upload",
            files={"file": (f"resume_{i}.pdf", pdf_bytes, "application/pdf")}
        )
        duration = time.time() - start
        if resp.status_code == 202:
            job_id = resp.json()["id"]
            print(f"[{i}] Accepted: {job_id} ({duration:.2f}s)")
            return job_id
        else:
            print(f"[{i}] Failed: {resp.status_code} - {resp.text}")
            return None
    except Exception as e:
        print(f"[{i}] Error: {e}")
        return None

async def poll_job(client, job_id, i):
    start = time.time()
    while True:
        resp = await client.get(f"/candidates/jobs/{job_id}")
        data = resp.json()
        status = data["status"]
        if status == "done":
            print(f"[{i}] Job {job_id} DONE in {time.time() - start:.2f}s")
            return True
        if status == "parse_failed":
            print(f"[{i}] Job {job_id} FAILED: {data.get('error_detail')}")
            return False
        await asyncio.sleep(1)

async def main():
    base_url = "http://127.0.0.1:8001"
    num_uploads = 20
    
    # Create a dummy PDF if none provided
    dummy_pdf = Path("tests/fixtures/sample_resume.pdf")
    if not dummy_pdf.exists():
        print("Please run tests once to generate fixtures or provide a PDF path.")
        # Try to find any pdf in tests/fixtures
        pdfs = list(Path("tests/fixtures").glob("*.pdf"))
        if pdfs:
            dummy_pdf = pdfs[0]
        else:
            print("No PDF found. Creating a very basic one...")
            dummy_pdf.parent.mkdir(parents=True, exist_ok=True)
            dummy_pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<\n/Root 1 0 R\n>>\n%%EOF")

    pdf_bytes = dummy_pdf.read_bytes()

    async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
        print(f"Firing {num_uploads} concurrent uploads...")
        start_time = time.time()
        
        upload_tasks = [upload_resume(client, pdf_bytes, i) for i in range(num_uploads)]
        job_ids = await asyncio.gather(*upload_tasks)
        
        valid_job_ids = [jid for jid in job_ids if jid]
        print(f"All {len(valid_job_ids)} uploads accepted. Polling for completion...")
        
        poll_tasks = [poll_job(client, jid, i) for i, jid in enumerate(valid_job_ids)]
        results = await asyncio.gather(*poll_tasks)
        
        total_duration = time.time() - start_time
        print(f"\nSummary: {sum(results)}/{num_uploads} completed successfully")
        print(f"Total time: {total_duration:.2f}s")

if __name__ == "__main__":
    asyncio.run(main())

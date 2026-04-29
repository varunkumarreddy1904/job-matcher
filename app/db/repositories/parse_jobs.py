from typing import Optional, Any
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
import uuid
from app.db.models import ParseJob

class ParseJobsRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self) -> ParseJob:
        job = ParseJob(status="pending")
        self.session.add(job)
        await self.session.flush()
        await self.session.refresh(job)
        return job

    async def get_by_id(self, job_id: uuid.UUID) -> Optional[ParseJob]:
        result = await self.session.execute(select(ParseJob).where(ParseJob.id == job_id))
        return result.scalar_one_or_none()

    async def update_status(
        self, 
        job_id: uuid.UUID, 
        status: str, 
        candidate_id: Optional[int] = None, 
        error_detail: Optional[dict[str, Any]] = None
    ) -> None:
        values = {"status": status}
        if candidate_id is not None:
            values["candidate_id"] = candidate_id
        if error_detail is not None:
            values["error_detail"] = error_detail
            
        await self.session.execute(
            update(ParseJob)
            .where(ParseJob.id == job_id)
            .values(**values)
        )
        await self.session.commit()

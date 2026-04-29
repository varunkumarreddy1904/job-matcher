from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.db.models import Candidate
from app.api.schemas import CandidateCreate

class CandidatesRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, candidate_data: CandidateCreate) -> Candidate:
        candidate = Candidate(
            full_name=candidate_data.full_name,
            email=candidate_data.email,
            raw_text=candidate_data.raw_text,
            skills=candidate_data.skills,
            total_experience=candidate_data.total_experience,
            education_level=candidate_data.education_level,
            education_field=candidate_data.education_field,
            source_category=candidate_data.source_category,
        )
        self.session.add(candidate)
        await self.session.flush()
        return candidate

    async def bulk_create(self, candidates_data: list[CandidateCreate]) -> list[Candidate]:
        candidates = [
            Candidate(
                full_name=d.full_name,
                email=d.email,
                raw_text=d.raw_text,
                skills=d.skills,
                total_experience=d.total_experience,
                education_level=d.education_level,
                education_field=d.education_field,
                source_category=d.source_category,
            )
            for d in candidates_data
        ]
        self.session.add_all(candidates)
        await self.session.flush()
        return candidates

    async def get_by_id(self, id: int) -> Candidate | None:
        result = await self.session.execute(select(Candidate).where(Candidate.id == id))
        return result.scalars().first()

    async def get_by_embedding_ids(self, ids: list[int]) -> list[Candidate]:
        result = await self.session.execute(select(Candidate).where(Candidate.id.in_(ids)))
        return list(result.scalars().all())

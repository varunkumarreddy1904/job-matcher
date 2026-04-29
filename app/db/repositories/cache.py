"""Job-description cache repository (job_cache table, Phase 7)."""

from typing import Any, Optional
from datetime import datetime, timezone, timedelta

from sqlalchemy import select, delete
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import JobCache

class CacheRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_hash(self, jd_hash: str, active_model_version: str) -> Optional[dict[str, Any]]:
        result = await self.session.execute(
            select(JobCache).where(JobCache.jd_hash == jd_hash)
        )
        row = result.scalar_one_or_none()
        
        if not row:
            return None
            
        now = datetime.now(timezone.utc)
        
        # Check expiration or version mismatch
        if row.expires_at < now or row.model_version != active_model_version:
            await self.session.execute(
                delete(JobCache).where(JobCache.jd_hash == jd_hash)
            )
            await self.session.flush()
            return None
            
        return row.top10_result

    async def upsert(
        self, 
        jd_hash: str, 
        top10: dict[str, Any], 
        model_version: str, 
        ttl_seconds: int
    ) -> None:
        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(seconds=ttl_seconds)
        
        stmt = insert(JobCache).values(
            jd_hash=jd_hash,
            top10_result=top10,
            model_version=model_version,
            cached_at=now,
            expires_at=expires_at
        )
        
        # On conflict (e.g., hash already exists), update it
        stmt = stmt.on_conflict_do_update(
            index_elements=['jd_hash'],
            set_=dict(
                top10_result=stmt.excluded.top10_result,
                model_version=stmt.excluded.model_version,
                cached_at=stmt.excluded.cached_at,
                expires_at=stmt.excluded.expires_at
            )
        )
        
        await self.session.execute(stmt)
        await self.session.flush()

    async def invalidate_by_model_version(self, version: str) -> int:
        """Called when a new model activates to clear old cache entries."""
        result = await self.session.execute(
            delete(JobCache).where(JobCache.model_version == version)
        )
        await self.session.flush()
        return result.rowcount

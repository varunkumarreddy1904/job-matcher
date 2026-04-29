"""Pivot 1: Ingest Snehaan Bhawal Kaggle Resume Dataset.

Source: https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset
CSV Columns: ID, Resume_str, Resume_html, Category
"""

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import argparse

from app.config import settings
from app.db.session import async_session_maker
from app.db.repositories.candidates import CandidatesRepository
from app.api.schemas import CandidateCreate
from app.engine.embeddings import EmbeddingService
from app.engine.retrieval import faiss_manager
from app.engine.parser import (
    extract_skills,
    extract_experience,
    extract_education_level
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

STATE_FILE = Path("data/kaggle/ingestion_state.json")

def load_state() -> dict[str, list[int]]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception as e:
            logger.warning(f"Failed to load state file: {e}")
    return {}

def save_state(state: dict[str, list[int]]):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2))

async def ingest_kaggle_resumes(
    csv_path: str,
    limit: Optional[int] = None,
    dry_run: bool = False,
    force: bool = False
):
    path = Path(csv_path)
    if not path.exists():
        logger.error(f"CSV file not found at {csv_path}")
        return

    logger.info(f"Reading CSV from {csv_path}...")
    df = pd.read_csv(path)
    
    if limit:
        df = df.head(limit)

    state = load_state()
    csv_key = path.name
    ingested_ids = state.get(csv_key, [])
    
    if not force:
        df = df[~df['ID'].isin(ingested_ids)]
        if df.empty:
            logger.info("All rows in this CSV (up to limit) already ingested. Use --force to re-ingest.")
            return

    logger.info(f"Processing {len(df)} rows...")
    
    # Pre-load embedding model
    embed_service = EmbeddingService()
    embed_service.load_model()
    
    batch_size = 100
    total_processed = 0
    new_ingested_ids = []

    for i in range(0, len(df), batch_size):
        batch_df = df.iloc[i : i + batch_size]
        
        candidates_to_create = []
        vectors_to_add = []
        ids_in_batch = []

        for _, row in batch_df.iterrows():
            row_id = int(row['ID'])
            resume_text = str(row['Resume_str'])
            category = str(row['Category'])

            # 1. Extract fields best-effort
            skills = extract_skills(resume_text)
            exp = extract_experience(resume_text)
            edu_level = extract_education_level(resume_text)
            edu_field = None  # Not available in current extractors
            
            # 2. Candidate data
            candidate_in = CandidateCreate(
                full_name=f"Candidate {row_id}",
                email=f"candidate_{row_id}@kaggle.local",
                raw_text=resume_text,
                skills=skills,
                total_experience=exp,
                education_level=edu_level,
                education_field=edu_field,
                source_category=category
            )
            
            if dry_run:
                logger.info(f"[DRY RUN] Would ingest: {candidate_in.full_name} ({category})")
                continue

            candidates_to_create.append(candidate_in)
            vectors_to_add.append(embed_service.embed(resume_text))
            ids_in_batch.append(row_id)

        if not dry_run and candidates_to_create:
            async with async_session_maker() as db:
                repo = CandidatesRepository(db)
                candidates = await repo.bulk_create(candidates_to_create)
                await db.commit()
                
                # Add to FAISS index
                for cand, vec in zip(candidates, vectors_to_add):
                    faiss_manager.add(cand.id, vec.reshape(1, -1))
                
                new_ingested_ids.extend(ids_in_batch)
                total_processed += len(candidates)
                
                if total_processed % 500 == 0 or i + batch_size >= len(df):
                    logger.info(f"Processed {total_processed} rows. FAISS size: {faiss_manager.size()}")

    if not dry_run:
        # Save FAISS index
        faiss_manager.save()
        
        # Update state
        current_ingested = set(ingested_ids)
        current_ingested.update(new_ingested_ids)
        state[csv_key] = list(current_ingested)
        save_state(state)
        logger.info(f"Ingestion complete. Total new candidates: {total_processed}")
    else:
        logger.info("Dry run complete. No changes made.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Kaggle Resume Dataset into Candidate Corpus")
    parser.add_argument("--csv-path", default="data/kaggle/Resume.csv", help="Path to Kaggle Resume.csv")
    parser.add_argument("--limit", type=int, help="Limit number of rows to process")
    parser.add_argument("--dry-run", action="store_true", help="Parse and print, no DB/FAISS writes")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if ID already in state file")
    
    args = parser.parse_args()
    
    asyncio.run(ingest_kaggle_resumes(
        csv_path=args.csv_path,
        limit=args.limit,
        dry_run=args.dry_run,
        force=args.force
    ))

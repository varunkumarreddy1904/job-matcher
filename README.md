# Job Matcher

Intelligent Job Matching and Ranking System — parses resumes (PDF/DOCX), embeds them with `all-MiniLM-L6-v2`, stores vectors in FAISS, and ranks candidates against a job description using XGBoost over six hand-engineered features. Recruiter feedback drives automatic model retraining without restarting the server.

See [ARCHITECTURE.md](../ARCHITECTURE.md) for the full system design.

---

## Local Quickstart

### Prerequisites

- Python 3.11+
- PostgreSQL 15+ running on `localhost:5432`

### Steps

```bash
# 1. Create the database
createdb job_matcher_dev

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/Scripts/activate   # Windows (Git Bash / PowerShell)
# source .venv/bin/activate      # macOS / Linux

# 3. Install dependencies
pip install -e ".[dev]"

# 4. Copy and configure environment
cp .env.example .env

# 5. Run database migrations
alembic upgrade head

# 6. Bootstrap the ML model (generates synthetic training data, ~2 min)
python scripts/bootstrap_synthetic.py --count 20000

# 7. Start the server
uvicorn app.main:app --reload
```

The API is now at `http://127.0.0.1:8000`. Interactive docs: `http://127.0.0.1:8000/docs`.

---

## API Summary

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness probe |
| GET | `/ready` | Readiness probe (DB + FAISS + model checks) |
| POST | `/candidates/upload` | Upload a resume (PDF or DOCX) — async, returns a parse job |
| POST | `/candidates/upload-bulk` | Bulk upload up to 10 resumes |
| GET | `/candidates/jobs/{id}` | Poll parse job status |
| GET | `/candidates/{id}` | Get a candidate's parsed profile |
| POST | `/match` | Match a job description against the candidate corpus |
| POST | `/feedback` | Submit a recruiter label (0 = reject, 1 = accept) |
| POST | `/admin/reload-faiss` | Hot-reload FAISS index from disk |

Full interactive docs: `http://127.0.0.1:8000/docs` — ReDoc: `http://127.0.0.1:8000/redoc`

---

## Environment Variables

Copy `.env.example` to `.env`. All defaults work out of the box for local development.

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `postgresql+asyncpg://postgres:postgres@localhost:5432/job_matcher_dev` | SQLAlchemy async connection string |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | Sentence-Transformers model used for resume and JD embeddings |
| `FAISS_INDEX_PATH` | `./volumes/faiss/index.bin` | Path to persist and load the FAISS index |
| `MODEL_REGISTRY_PATH` | `./volumes/models` | Directory for trained XGBoost model versions |
| `RETRAIN_THRESHOLD_N` | `100` | Unconsumed recruiter feedback rows that trigger auto-retraining |
| `REGRESSION_TOLERANCE` | `0.02` | Max NDCG@10 drop allowed before a new model version is rejected |
| `MATCH_CONFIDENCE_THRESHOLD` | `0.5` | Fallback confidence threshold for models without a stored threshold |
| `TARGET_PRECISION_AT_10` | `0.7` | Minimum Precision@10 required to activate a newly trained model |
| `LOG_LEVEL` | `INFO` | Python logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `FAISS_SNAPSHOT_INTERVAL_SEC` | `300` | How often (seconds) the background worker snapshots FAISS to disk |
| `CACHE_TTL_SECONDS` | `3600` | Time-to-live (seconds) for cached match results in the `job_cache` table |
| `ADMIN_TOKEN` | `secret-token` | Token for admin endpoints — **change before any non-local use** |
| `APP_ENV` | `dev` | Environment name; `prod` switches to JSON-only structured logging |
| `API_HOST` | `127.0.0.1` | Bind host for uvicorn |
| `API_PORT` | `8000` | Bind port for uvicorn |
| `MAX_CONCURRENT_INGESTIONS` | `5` | Maximum simultaneous background parse/embed jobs |

---

## Phase-by-Phase Feature Map

| Phase | Feature | Status |
|-------|---------|--------|
| 1a | App skeleton, health/ready endpoints, DB migrations, structured JSON logging | ✅ Complete |
| 2 | PDF upload → parse → embed → FAISS `IndexFlatIP` | ✅ Complete |
| 3 | `POST /match`, FAISS retrieval, 6-feature engineering, XGBoost inference | ✅ Complete |
| 4 | Synthetic cold-start data generation, real XGBoost v1 training, model registry | ✅ Complete |
| 5 | Recruiter feedback loop, auto-retraining trigger, hot model swap, NDCG regression guard | ✅ Complete |
| 6 | Async upload with `BackgroundTasks`, parse-job polling, DOCX support, per-request tracing | ✅ Complete |
| 7 | Job cache TTL, periodic FAISS snapshots, hot-reload without downtime, LRU in-memory cache | ✅ Complete |
| **8** | **Containerization** | **❌ Intentionally skipped** — runs locally via `uvicorn` against PostgreSQL |
| 9 | OpenAPI polish, README, DOCX structured extraction | Done |

---

## Common Operations

### Bootstrap the ML model

Required once after a fresh database setup. Generates synthetic training data and trains the initial XGBoost model:

```bash
python scripts/bootstrap_synthetic.py --count 20000
```

### Load a real-world resume corpus (optional)

Download `Resume.csv` from the [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset), place it at `data/kaggle/Resume.csv`, then:

```bash
python scripts/ingest_kaggle_resumes.py --limit 500
```

### Trigger retraining manually

Retraining fires automatically when `RETRAIN_THRESHOLD_N` recruiter feedback rows accumulate. To trigger it manually or evaluate the active model:

```bash
python scripts/eval_model.py --version active --tune-threshold
```

### Rebuild the FAISS index from Postgres

Use this if the FAISS index diverges from the database (e.g., after a crash):

```bash
python scripts/rebuild_faiss.py
```

To hot-reload a previously snapshotted index without rebuilding:

```bash
curl -X POST http://localhost:8000/admin/reload-faiss \
  -H "X-Admin-Token: CHANGE_ME"
```

### Roll back to a previous model version

```bash
python - <<'EOF'
from app.ml.registry import ModelRegistry
r = ModelRegistry("./volumes/models")
r.activate("v1")   # replace with the target version label
print("Active version:", r.get_active_version())
EOF
```

---

## Troubleshooting

**`GET /ready` returns `xgboost_model: false`**
The ML model has not been trained. Run the bootstrap script:
```bash
python scripts/bootstrap_synthetic.py --count 20000
```

**`GET /ready` returns `faiss: false` or `/match` returns 0 results**
The FAISS index is empty. Upload at least one resume, or rebuild from Postgres:
```bash
python scripts/rebuild_faiss.py
```

**`GET /ready` returns `database: false`**
PostgreSQL is not reachable. Verify it is running and that `DATABASE_URL` in `.env` is correct:
```bash
pg_isready -h localhost -p 5432
```

**`uvicorn` fails with "address already in use" on port 8000**
Kill the stale process or change `API_PORT` in `.env`:
```bash
# Windows
netstat -ano | findstr :8000
taskkill /PID <pid> /F

# macOS / Linux
lsof -ti:8000 | xargs kill -9
```

**First startup is slow (model download)**
On first run, `all-MiniLM-L6-v2` (~90 MB) is downloaded and cached in `~/.cache/torch/sentence_transformers/`. Subsequent startups load from cache and are fast.

---

## Deployment

This project is configured for local development only. Containerization (Docker) is intentionally out of scope; run the server with `uvicorn app.main:app --reload` against a local PostgreSQL instance.

---

## Known Limitations & Future Work

- **No authentication on recruiter-facing endpoints.** `/feedback`, `/match`, and `/candidates` are currently open. In production these would be secured with JWT/OAuth2, and `recruiter_id` would be derived from the authenticated token rather than accepted as a client-supplied field. Without this, arbitrary labels could poison the training data.

- **In-process FAISS prevents horizontal scaling.** The FAISS index lives in each API process's memory. Running multiple pods would cause each pod to serve a diverging view of the corpus. A production deployment would use a shared vector store (Pinecone, Weaviate, or a dedicated FAISS server).

- **Skill extraction uses a fixed 55-term taxonomy.** The regex-based `extract_skills` function only recognises skills present in `COMMON_SKILLS`. Resumes with domain-specific or emerging technologies are ingested with partial coverage. A production system would use an NER model (fine-tuned SpaCy or an LLM extraction step).

---

## Quick Smoke Test

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

## Makefile Targets

| Target | Command |
|--------|---------|
| `install` | `pip install -e ".[dev]"` |
| `migrate` | `alembic upgrade head` |
| `run` | `uvicorn app.main:app --reload` |
| `test` | `pytest tests/` |
| `lint` | `ruff check` + `mypy` |

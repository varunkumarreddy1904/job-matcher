.PHONY: install migrate run test lint

install:
	pip install -e ".[dev]"

migrate:
	alembic upgrade head

run:
	uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

test:
	pytest tests/

lint:
	ruff check app/ tests/
	mypy app/

.PHONY: install db migrate ingest embed test lint format serve

install:
	uv sync

db:
	docker compose up -d --wait db

migrate:
	uv run citewise migrate

ingest:
	uv run citewise ingest-docs
	uv run citewise ingest-issues --max-issues 500

embed:
	uv run citewise embed

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

serve:
	uv run uvicorn citewise.api.app:app --reload

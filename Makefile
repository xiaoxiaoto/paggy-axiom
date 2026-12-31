.PHONY: dev lint format typecheck arch-check test check-all wechat-up wechat-down

dev:
	uv run main.py

wechat-up:
	docker compose -f docker-compose.wechat.yml up -d

wechat-down:
	docker compose -f docker-compose.wechat.yml down

lint:
	uv run ruff check

format:
	uv run ruff format

typecheck:
	uv run pyright

arch-check:
	uv run lint-imports
	uv run pytest tests/architecture/

test:
	uv run pytest

check-all: lint format typecheck arch-check test

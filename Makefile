.PHONY: install test lint

install:
	pip install -r requirements.txt pytest ruff

test:
	pytest -q

lint:
	ruff check .

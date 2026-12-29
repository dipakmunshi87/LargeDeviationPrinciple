.PHONY: install test lint format figures clean help

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'

install:  ## Install package in dev mode
	pip install -e ".[dev]"

test:  ## Run tests with coverage
	pytest tests/ -v --cov=ldp --cov-report=term-missing

lint:  ## Run linters
	flake8 src/ tests/ --max-line-length=100 --ignore=E203,W503
	black --check src/ tests/
	isort --check-only src/ tests/

format:  ## Auto-format code
	black src/ tests/
	isort src/ tests/

figures:  ## Generate all figures
	python examples/ldp_cosmology.py

docs:  ## Open lecture notes
	open docs/lecture_three_pillars.html

clean:  ## Remove build artifacts
	rm -rf build/ dist/ *.egg-info src/*.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

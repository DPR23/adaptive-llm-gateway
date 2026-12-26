PYTHON ?= python

.DEFAULT_GOAL := help
.PHONY: help install test lint typecheck run demo demo-down train eval-cache bench lock

help: ## List the targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 14

install: ## Install everything for development, and download the embedding model
	$(PYTHON) -m pip install -e ".[dev,ml,anthropic]"
	$(PYTHON) scripts/download_model.py

test: ## Unit and integration tests; those that need Redis or Postgres skip without their URLs
	$(PYTHON) -m pytest

lint: ## Lint and formatting
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

typecheck: ## Strict type checking
	$(PYTHON) -m mypy

run: ## Run the gateway on port 8000 with mock upstreams and no infrastructure
	$(PYTHON) -m llmgate --config config/demo.yaml

demo: ## Start the full stack in Docker with mock upstreams; needs no API keys
	docker compose up --build --detach --wait
	@echo
	@echo "Gateway     http://localhost:8000   (Authorization: Bearer demo-key)"
	@echo "Dashboard   http://localhost:3000"
	@echo "Prometheus  http://localhost:9090/alerts"
	@echo
	@echo "Try: curl -i localhost:8000/v1/chat/completions -H 'authorization: Bearer demo-key' \\"
	@echo "       -d '{\"messages\": [{\"role\": \"user\", \"content\": \"What is a mutex?\"}]}'"

demo-down: ## Stop the stack and delete its data
	docker compose down --volumes

train: ## Download the routing data, then train and evaluate the router
	$(PYTHON) scripts/download_routing_data.py
	$(PYTHON) scripts/train_router.py

eval-cache: ## Download the question pairs, then evaluate the semantic cache
	$(PYTHON) scripts/download_mqp.py
	$(PYTHON) scripts/eval_cache.py

bench: ## Load-test the gateway
	$(PYTHON) -m bench

lock: ## Pin the image's dependencies after changing pyproject.toml; needs uv
	uv pip compile --quiet pyproject.toml --extra anthropic --generate-hashes \
		--python-version 3.13 --python-platform linux \
		--custom-compile-command "make lock" --output-file deploy/requirements.lock

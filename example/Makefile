.PHONY: help load_env clear run_local setup setup_in_aml_ci run_local_in_aml_ci
.DEFAULT_GOAL := help

# Check for .env file and load environment variables
-include .env
export $(shell sed -n 's/=.*//' .env)

SHELL := /bin/bash
target_title = @echo -e "\n\e[34m»»» 🧩 \e[96m$(1)\e[0m..."

help: ## 💬 This help message :)
	@grep -E '[a-zA-Z_-]+:.*?## .*$$' $(firstword $(MAKEFILE_LIST)) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-25s\033[0m %s\n", $$1, $$2}'

load_env: ## 📃 Load .env file
	$(call target_title, "loading env file") \
	&& source .env

clear: ## ❌ Clear output folder
	$(call target_title, "clearing output folder") \
	&& rm -rf experiment/output

run_local: ## 🏃 Run experiment locally
	$(call target_title, "running experiment locally") \
	&& source .venv/bin/activate \
	&& uv run python -m evee.evaluate_locally --config experiment/config.yaml --env example/.env

run_aml: ## 🏃 Run experiment remotely on Azure ML Compute Cluster
	$(call target_title, "running experiment remotely on Azure ML Compute Cluster") \
	&& source .venv/bin/activate \
	&& uv run python -m evee.evaluate_on_aml --config experiment/config.yaml --env example/.env --stream-logs False

setup: ## 🛠️  Setup environment
	$(call target_title, "setting up environment") \
	&& uv sync

lint: ## 🧹 Lint and format code
	$(call target_title, "linting the codebase") \
	&& ruff check --fix . && ruff format .

setup_in_aml_ci: ## 🛠️  Setup Azure ML compute env
	$(call target_title,"setting up environment") && \
	if ! conda info --envs | grep -q "^example_py312" ; then \
	    conda config --add channels conda-forge && \
	    conda config --set channel_priority strict && \
	    conda create -y -n example_py312 python=3.12 uv pip ; \
	fi && \
	eval "$$(conda shell.bash hook)" && \
	conda activate example_py312 && \
	export UV_PROJECT_ENVIRONMENT="$$CONDA_PREFIX" && \
	uv sync

run_local_in_aml_ci: ## 🏃 Run experiment locally inside AML compute
	$(call target_title,"running experiment locally") && \
	eval "$$(conda shell.bash hook)" && \
	conda activate example_py312 && \
	UV_PROJECT_ENVIRONMENT="$$CONDA_PREFIX" \
	uv run python -m evee.evaluate_locally \
	    --config experiment/config.yaml --env example/.env

run_api: ## 🚀 Start demo API server
	$(call target_title, "starting demo API server") \
	&& cd api && export $$(grep -v '^#' .env | xargs) && uv run uvicorn app:app --host $${HOST:-0.0.0.0} --port $${PORT:-8000} --reload

# Docker targets
docker-api: ## 🐳 Build and run API in Docker container
	$(call target_title, "building Docker image")
	cd .. && docker build -f example/Dockerfile.api -t example-api .
	$(call target_title, "running API in Docker")
	docker run -p 8000:8000 --env-file api/.env example-api

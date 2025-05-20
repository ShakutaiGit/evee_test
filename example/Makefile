.PHONY: help load_env clear run_local setup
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

run_local: ## 🏃‍♂️ Run local experiment
	$(call target_title, "running experiment locally") \
	$(eval PROJECT_ROOT := $(realpath $(CURDIR)/../../)) \
	&& echo "PROJECT_ROOT: $(PROJECT_ROOT)" \
	&& PYTHONPATH="$(PROJECT_ROOT)" poetry run python -m experiment.evaluate_SQuAD

setup: ## 🛠️ Setup environment
	$(call target_title, "setting up environment") \
	&& poetry config virtualenvs.in-project true && python -m venv .venv && VIRTUAL_ENV=.venv poetry install
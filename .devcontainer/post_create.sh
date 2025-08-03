#!/bin/bash

echo "🔧 Installing ruff globally..."
uv tool install ruff@latest

echo "🔧 Installing pre-commit hooks..."
sudo ./scripts/install-pre-commit-hook.sh

echo "🔧 Setting up project dependencies..."
# Find all Makefiles recursively and execute 'make setup' in their directories
find . -type f -name "Makefile" -execdir sh -c 'echo "Running make setup in $(pwd)" && make setup' \;
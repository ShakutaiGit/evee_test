FROM python:3.12-slim

RUN apt-get update && apt-get install -y make curl && rm -rf /var/lib/apt/lists/*

# Define build argument for project name
ARG PROJECT_NAME=example

# Install UV
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV UV_PYTHON=3.12

RUN mkdir -p /src/${PROJECT_NAME}
COPY ${PROJECT_NAME}/pyproject.toml /src/${PROJECT_NAME}
RUN mkdir -p /src/model_evaluation_framework
COPY model_evaluation_framework/pyproject.toml /src/model_evaluation_framework
WORKDIR /src/${PROJECT_NAME}
RUN uv sync

# Production-ready Dockerfile for Hermes API server
# Optimized for FastAPI/uvicorn with stateless design
FROM ghcr.io/c-daly/logos-foundry:0.7.7@sha256:168f1f6ee695452fdaafecf7f9b946e5afa7679c1265766ca09f962650e9a1ac

# Add metadata labels following OCI standards
LABEL org.opencontainers.image.title="Hermes API" \
      org.opencontainers.image.description="Stateless language & embedding tools for Project LOGOS" \
      org.opencontainers.image.vendor="Project LOGOS Team" \
      org.opencontainers.image.source="https://github.com/c-daly/hermes" \
      org.opencontainers.image.licenses="MIT"

# Set working directory
WORKDIR /app/hermes

# Copy application code and configuration
COPY src/ ./src/
COPY pyproject.toml poetry.lock README.md ./

# Install ML dependencies only when requested to keep standard images small
ARG HERMES_INSTALL_ML=0

# Note: foundry base already has Poetry and common dependencies (virtualenvs.create=false)
# For ML builds, pip installs CPU-only torch from the PyTorch wheel index, then
# Poetry installs the remaining ML deps via the ml-gpu extra. The ml-gpu extra
# now pins torch>=2.7.0, so the pre-installed CPU build must satisfy that floor;
# otherwise Poetry re-resolves torch from the default index (large CUDA wheels).
RUN if [ "$HERMES_INSTALL_ML" = "1" ]; then \
      pip install --no-cache-dir --force-reinstall numpy && \
      pip install --no-cache-dir \
        torch==2.7.1 \
        torchaudio==2.7.1 \
        torchvision==0.22.1 \
        --index-url https://download.pytorch.org/whl/cpu && \
      poetry install --only main --extras ml-gpu --extras otel --no-interaction --no-ansi && \
      poetry run python -m spacy download en_core_web_sm; \
    else \
      poetry install --only main --extras otel --no-interaction --no-ansi; \
    fi

# WordNet corpus for the /type-cluster noun-headedness gate (#152). The gate
# gracefully no-ops if the corpus is absent, but ship it so the gate is active.
RUN poetry run python -m nltk.downloader -q wordnet omw-1.4

# Expose the API port
EXPOSE 8080

# Allow build-time injection of Hermes LLM configuration
ARG HERMES_LLM_PROVIDER=echo
ARG HERMES_LLM_API_KEY=
ARG HERMES_LLM_MODEL=gpt-4o-mini
ARG HERMES_LLM_BASE_URL=https://api.openai.com/v1

# Set environment variables (can be overridden at runtime)
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/hermes/src \
    HERMES_LLM_PROVIDER=${HERMES_LLM_PROVIDER} \
    HERMES_LLM_API_KEY=${HERMES_LLM_API_KEY} \
    HERMES_LLM_MODEL=${HERMES_LLM_MODEL} \
    HERMES_LLM_BASE_URL=${HERMES_LLM_BASE_URL}

# Add healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8080/ || exit 1

# Run the server
CMD ["poetry", "run", "uvicorn", "hermes.main:app", "--host", "0.0.0.0", "--port", "8080"]

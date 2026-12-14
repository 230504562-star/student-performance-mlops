# Multi-stage build: stage 1 installs dependencies, stage 2 copies only what
# is needed to run -> smaller, safer final image.

# ---------- Stage 1: builder ----------
FROM python:3.11-slim AS builder
WORKDIR /app
RUN pip install --no-cache-dir poetry==1.8.3 poetry-plugin-export
COPY pyproject.toml ./
RUN poetry lock --no-update && \
    poetry export --only main -f requirements.txt -o requirements.txt --without-hashes && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---------- Stage 2: runtime ----------
FROM python:3.11-slim AS runtime
WORKDIR /app
RUN useradd --create-home appuser
COPY --from=builder /install /usr/local
COPY src/ ./src/
COPY params.yaml ./
COPY models/ ./models/
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "student_perf.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

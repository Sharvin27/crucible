# Multi-stage: build the React dashboard, then a slim API image that serves envs + tracking + dashboard.
FROM node:22-alpine AS web
WORKDIR /web
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.11-slim AS api
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY crucible ./crucible
RUN pip install --no-cache-dir ".[server]" psycopg2-binary
COPY --from=web /web/dist ./web/dist
RUN useradd -m crucible && chown -R crucible /app
USER crucible
EXPOSE 8080
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/healthz')"
CMD ["uvicorn", "crucible.server.app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]

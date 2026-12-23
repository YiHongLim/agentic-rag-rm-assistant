# One image for the API, the screen and the one-time setup (the compose file picks the command).
# NOT BUILT OR RUN YET: Docker was not installed where this was written. See README.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/app

# Non-root user. The embedding model is cached under its home (a named volume in compose).
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app /home/app/.cache/chroma \
    && chown -R app:app /app /home/app

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=app:app app ./app
COPY --chown=app:app eval ./eval

USER app

# Overridden per service in docker-compose.yml.
CMD ["python", "-m", "app.api.main"]

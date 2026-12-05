FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    INSURE_REC_HOST=0.0.0.0 \
    INSURE_REC_PORT=8000 \
    INSURE_REC_DB_PATH=/tmp/insure_rec_features.db

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY configs ./configs
COPY src ./src
COPY sample_data ./sample_data
COPY tests ./tests

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

CMD ["python3", "-m", "insure_rec_features.server", "--host", "0.0.0.0", "--port", "8000"]

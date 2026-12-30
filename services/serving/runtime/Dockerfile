
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=8080

WORKDIR /app

COPY serving/runtime/requirements.txt ./requirements.txt



RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        gcc \
        libc6-dev \
        linux-libc-dev \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt \
    && apt-get purge -y gcc \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*



COPY serving/__init__.py ./serving/__init__.py
COPY serving/runtime/ ./serving/runtime/

EXPOSE 8080 8081 9090

ENTRYPOINT ["python", "-m", "serving.runtime.main"]

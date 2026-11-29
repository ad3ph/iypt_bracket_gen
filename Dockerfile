# Full genetic run (tools/generate.py) in a container.
# Usage: docker compose up --build -d   (reports appear in ./results)
FROM python:3.14-slim

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# numba's compile cache must be writable for the non-root user
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache

WORKDIR /app
COPY src/ src/
COPY tools/ tools/

ENTRYPOINT ["python", "tools/generate.py", "--out-dir", "/results"]

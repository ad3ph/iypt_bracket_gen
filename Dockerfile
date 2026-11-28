# Full genetic run (run_all.py) in a container.
# Usage: docker compose up --build -d   (results appear in ./results)
FROM python:3.14-slim

# versions the optimizer was developed and tested with
RUN pip install --no-cache-dir numpy==2.5.5 numba==0.68.1

# numba's compile cache must be writable for the non-root user
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache

WORKDIR /app
COPY run_all.py ./
COPY src/ src/
COPY utils/__init__.py utils/check_clusters.py utils/check_fu.py utils/

ENTRYPOINT ["python", "run_all.py", "--out-dir", "/results"]

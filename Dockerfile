# Full genetic run (tools/generate.py) in a container.
# Usage: docker compose up --build -d   (reports appear in ./reports/gen_opt_...)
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

# reports go to /app/reports/<--out-dir or gen_opt_<all|!3n>_<attempts>_<dd.mm.yy>>; mount ./reports there
ENTRYPOINT ["python", "tools/generate.py"]

# FL-NIDS scoring API: CPU-only image.
# Build:  docker build -t fl-nids-api .
# Run:    docker run -p 8000:8000 fl-nids-api
#         (mount a different bundle with -v ${PWD}/artifacts:/app/artifacts:ro)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FLNIDS_ARTIFACTS=/app/artifacts

WORKDIR /app

# Torch must match scikit-learn's pickle and the model checkpoint; pin it in
# production to the versions in fl-env (pip freeze).
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --index-url ${TORCH_INDEX} torch \
 && pip install -r requirements.txt

COPY app ./app
COPY artifacts ./artifacts

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if b'\"model_loaded\":true' in urllib.request.urlopen('http://127.0.0.1:8000/health').read() else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

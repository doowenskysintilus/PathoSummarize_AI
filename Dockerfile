ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE} AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*

COPY . /app

RUN python -m pip install --upgrade pip setuptools wheel \
    && if [ -f requirements.txt ]; then \
        pip install -r requirements.txt; \
    else \
        pip install \
          fastapi \
          "uvicorn[standard]" \
          streamlit \
          python-dotenv \
          pyyaml \
          torch \
          transformers \
          peft \
          datasets \
          sentence-transformers \
          rouge-score \
          bert-score \
          faiss-cpu \
          chromadb; \
    fi

ENV PYTHONPATH=/app/src

FROM base AS api
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS streamlit
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]

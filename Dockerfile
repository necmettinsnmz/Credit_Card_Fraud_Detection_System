FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir flask>=3.0 gunicorn>=22.0 numpy>=1.26 pandas>=2.1 scikit-learn>=1.4

COPY pyproject.toml ./
COPY src/ ./src/
COPY templates/ ./templates/
COPY models/ ./models/
COPY app.py ./

RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 5000

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "app:app"]

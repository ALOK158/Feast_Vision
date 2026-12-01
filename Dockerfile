FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN sed '/^streamlit[<=>!~]/d' requirements.txt > /tmp/requirements-api.txt \
    && pip install --no-cache-dir -r /tmp/requirements-api.txt \
    && rm /tmp/requirements-api.txt

COPY api ./api
COPY food_classifier_model ./food_classifier_model

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

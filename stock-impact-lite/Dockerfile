FROM python:3.12-slim

WORKDIR /app

# libgomp1 is required by LightGBM on slim Debian images
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY tests ./tests
COPY .env.example ./.env.example

EXPOSE 8095
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8095"]


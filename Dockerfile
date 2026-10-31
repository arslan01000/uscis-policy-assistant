FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY uscis_assistant/ uscis_assistant/
COPY web/ web/

RUN useradd --create-home app
USER app

# Render/Fly/Railway inject PORT; default 8000 for local `docker run`.
CMD ["sh", "-c", "uvicorn uscis_assistant.api:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]

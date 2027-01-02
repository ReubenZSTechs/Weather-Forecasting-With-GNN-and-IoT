# Build from the project folder, because the backend also needs the ml folder:
#   docker build -f backend/Dockerfile .
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

RUN pip install --no-cache-dir torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY ml/src ml/src
COPY backend backend

# Do not run the server as root
RUN useradd --no-create-home appuser
USER appuser

EXPOSE 8000
# One worker only: the hourly forecast job runs inside this process
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]

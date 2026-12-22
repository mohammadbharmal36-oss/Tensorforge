FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends g++ curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN --mount=type=bind,target=/source if [ -d /source/wheels ]; then pip install --no-index --find-links=/source/wheels -r requirements.txt; else pip install --no-cache-dir -r requirements.txt; fi
COPY engine.cpp build.sh checksums fetch.sh ./
RUN sh build.sh
COPY runtime.py server.py index.html ./
EXPOSE 8080
CMD ["sh","-c","sha256sum -c checksums && exec python -m uvicorn server:app --host 0.0.0.0 --port 8080"]

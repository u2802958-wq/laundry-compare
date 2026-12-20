# Google Cloud Run 용 (Hugging Face Spaces Docker 에서도 동작). 미리보기는 server/run.sh 로 실행한다.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /app
COPY server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user server/ .
RUN mkdir -p /app/data /app/models && chown -R user /app
USER user
ENV PORT=7860 DATA_DIR=/app/data PARTS_DIR=/app/parts
EXPOSE 7860
CMD ["sh", "-c", "python -m uvicorn app:app --host 0.0.0.0 --port ${PORT}"]

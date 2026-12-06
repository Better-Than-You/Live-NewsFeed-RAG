FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    NEWSRAG_CHROMA_PATH=/data/vector_db \
    NEWSRAG_ARTICLES_PATH=/data/articles.jsonl

# CPU-only torch keeps the image far smaller than the default CUDA build
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Bake the embedding model into the image so the first request is fast
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY src ./src
COPY data/feeds.txt ./data/feeds.txt

VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "newsrag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.13-slim

# Hugging Face Spaces runs containers as user 1000, so create it up front
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/home/user/.cache/huggingface \
    NEWSRAG_CHROMA_PATH=/app/vector_db \
    NEWSRAG_ARTICLES_PATH=/app/eval/corpus.jsonl
WORKDIR /app

# CPU-only torch keeps the image far smaller than the default CUDA build
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user src ./src
COPY --chown=user data/feeds.txt ./data/feeds.txt
COPY --chown=user eval/corpus.jsonl ./eval/corpus.jsonl
RUN chown user:user /app
USER user

# Bake both models and a demo index (the frozen eval corpus) into the image,
# so the app starts fast and answers questions without any download or ingest.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')" \
 && python -m newsrag.index.pipeline

EXPOSE 7860
CMD ["uvicorn", "newsrag.api.app:app", "--host", "0.0.0.0", "--port", "7860"]

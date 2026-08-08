FROM python:3.11-slim

# curl: used by the HEALTHCHECK below (and handy for debugging).
# build-essential: fallback in case any dependency has no prebuilt wheel
# for the target architecture (e.g. some arm64 hosts).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first so this layer is cached across code-only changes.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir ollama lancedb pyarrow

# Bake the default local embedding model into the image at build time, so
# the container needs no internet access at runtime for anything other
# than talking to your Ollama server.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY . .

ENV LIBRARIAN_DB_PATH=/data/librarian.db \
    LIBRARIAN_CHROMA_PATH=/data/chroma \
    LIBRARIAN_LANCEDB_PATH=/data/lancedb \
    LIBRARIAN_VECTORIZER=sentence-transformers \
    LIBRARIAN_VECTOR_STORE=chroma \
    LIBRARIAN_LLM_PROVIDER=ollama \
    LIBRARIAN_OLLAMA_MODEL=llama3.1 \
    OLLAMA_HOST=http://host.docker.internal:11434 \
    PYTHONUNBUFFERED=1

VOLUME ["/data"]
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "librarian/ui/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

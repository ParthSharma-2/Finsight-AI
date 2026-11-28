FROM python:3.11-slim

# Hugging Face Spaces runs containers as UID 1000
RUN useradd -m -u 1000 user

WORKDIR /home/user/app

# Install CPU-only PyTorch first to avoid downloading ~2.5GB of CUDA libraries
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user:user requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

COPY --chown=user:user . .

RUN mkdir -p data/raw data/processed/chroma_db /home/user/.cache/huggingface && \
    chown -R user:user /home/user

USER user

ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PORT=7860

# Pre-cache embedding model and seed baseline ChromaDB + SQLite during image build
RUN python seed_rag.py

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]

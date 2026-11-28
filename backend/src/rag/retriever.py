import os
import sys

sys.path.insert(0, os.path.abspath("."))

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

load_dotenv()

CHROMA_PATH = "data/processed/chroma_db"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"

_embedding_model = None


class HuggingFaceRouterEmbeddings(Embeddings):
    """Lightweight BAAI/bge-small-en-v1.5 embeddings via Hugging Face Serverless Router (0 MB local PyTorch RAM)."""

    def __init__(self, api_key: str, model: str = EMBED_MODEL_NAME):
        from huggingface_hub import InferenceClient

        self.client = InferenceClient(provider="hf-inference", api_key=api_key)
        self.model = model

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            res = self.client.feature_extraction(text=batch, model=self.model, normalize=True)
            if hasattr(res, "tolist"):
                res = res.tolist()
            if batch and isinstance(res[0], float):
                vectors.append(res)
            else:
                vectors.extend(res)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed_batch(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]


class CohereHttpEmbeddings(Embeddings):
    """Lightweight Cohere REST embeddings (384-dim, zero extra SDK/PyTorch overhead)."""

    def __init__(self, api_key: str, model: str = "embed-english-light-v3.0"):
        self.api_key = api_key
        self.model = model

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        import httpx

        vectors: list[list[float]] = []
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        batch_size = 64
        with httpx.Client(timeout=30.0) as client:
            for i in range(0, len(texts), batch_size):
                payload = {
                    "texts": texts[i : i + batch_size],
                    "model": self.model,
                    "input_type": input_type,
                }
                resp = client.post("https://api.cohere.com/v1/embed", json=payload, headers=headers)
                resp.raise_for_status()
                vectors.extend(resp.json()["embeddings"])
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "search_document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "search_query")[0]


class GeminiHttpEmbeddings(Embeddings):
    """Lightweight Google Gemini REST embeddings (zero PyTorch overhead)."""

    def __init__(self, api_key: str, model: str = "models/gemini-embedding-001"):
        self.api_key = api_key
        self.model = model

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        import httpx

        vectors: list[list[float]] = []
        url = f"https://generativelanguage.googleapis.com/v1beta/{self.model}:batchEmbedContents?key={self.api_key}"
        batch_size = 50
        with httpx.Client(timeout=30.0) as client:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                payload = {
                    "requests": [
                        {"model": self.model, "content": {"parts": [{"text": t}]}}
                        for t in batch
                    ]
                }
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                vectors.extend(item["values"] for item in resp.json()["embeddings"])
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed_batch(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]


def get_embedding_model() -> Embeddings:
    """
    Return the active embedding backend.
    Uses local SentenceTransformers when installed locally (unless USE_REMOTE_EMBEDDINGS=true);
    falls back to zero-RAM remote embedding APIs (HF Router -> Cohere -> Gemini) on Render/cloud.
    """
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model

    force_remote = os.getenv("USE_REMOTE_EMBEDDINGS", "").lower() in {"1", "true", "yes"}
    if not force_remote:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings

            print("Loading local HuggingFace embedding model...")
            _embedding_model = HuggingFaceEmbeddings(
                model_name=EMBED_MODEL_NAME,
                model_kwargs={"device": "cpu"},
            )
            return _embedding_model
        except ImportError:
            pass

    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if hf_token:
        print("Using Hugging Face Router embeddings (BAAI/bge-small-en-v1.5)...")
        _embedding_model = HuggingFaceRouterEmbeddings(api_key=hf_token)
        return _embedding_model

    cohere_key = os.getenv("COHERE_API_KEY")
    if cohere_key:
        print("Using Cohere REST embeddings (embed-english-light-v3.0)...")
        _embedding_model = CohereHttpEmbeddings(api_key=cohere_key)
        return _embedding_model

    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        print("Using Gemini REST embeddings (gemini-embedding-001)...")
        _embedding_model = GeminiHttpEmbeddings(api_key=gemini_key)
        return _embedding_model

    raise RuntimeError(
        "No embedding backend available. Install sentence-transformers locally or set HF_TOKEN, COHERE_API_KEY, or GEMINI_API_KEY."
    )


def get_vectorstore():
    embeddings = get_embedding_model()
    return Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings,
    )


def retrieve_documents(query: str, k: int = 5) -> list[Document]:
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
    return retriever.invoke(query.strip())


def format_context(docs: list[Document]) -> str:
    return "\n\n---\n\n".join([
        f"Source (Page {doc.metadata.get('page', 'unknown')}):\n{doc.page_content}"
        for doc in docs
    ])

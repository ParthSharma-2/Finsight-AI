import warnings
warnings.filterwarnings("ignore")
import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.retriever import get_embedding_model

load_dotenv()

CHROMA_PATH = "data/processed/chroma_db"
DATA_PATH = "data/raw"

def load_pdf(file_path: str):
    print(f"Loading PDF: {file_path}")
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages")
    return documents

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        length_function=len,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks

def create_vectorstore(chunks):
    print("Creating embeddings locally — no rate limits...")
    os.makedirs(CHROMA_PATH, exist_ok=True)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embedding_model(),
        persist_directory=CHROMA_PATH
    )
    print(f"Vectorstore created at {CHROMA_PATH}")
    return vectorstore

def load_vectorstore():
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=get_embedding_model()
    )
    return vectorstore

def ingest_document(file_path: str):
    documents = load_pdf(file_path)
    if not documents:
        raise ValueError("The uploaded PDF could not be read or contains no pages.")
    
    total_text = "".join(doc.page_content.strip() for doc in documents)
    if len(total_text) < 20:
        raise ValueError("No extractable text found in the PDF. Please upload a document with digital text rather than scanned images.")
        
    chunks = split_documents(documents)
    if not chunks:
        raise ValueError("Document could not be split into text segments.")

    vectorstore = create_vectorstore(chunks)
    return vectorstore

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python ingestion.py <path_to_pdf>")
        sys.exit(1)
    ingest_document(sys.argv[1])

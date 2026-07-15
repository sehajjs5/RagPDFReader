"""
Minimal RAG (Retrieval-Augmented Generation) agent for chatting with a PDF.

The 6 steps of RAG, each mapped to one function below:

  1. LOAD      -> extract_text_from_pdf()   read raw text out of the PDF
  2. CHUNK     -> chunk_text()              split text into small overlapping pieces
  3. EMBED     -> embed_chunks()            turn each chunk into a vector
  4. STORE     -> (just a numpy array, see VectorStore) our "database"
  5. RETRIEVE  -> VectorStore.search()      find the chunks most similar to the question
  6. GENERATE  -> generate_answer()         hand retrieved chunks + question to an LLM

Nothing here is optimized for production. It's written so every step is
visible and debuggable — swap any piece out once you understand it.
"""

import os
import sys
import argparse
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import google as genai
from google.genai import Client

# ---------------------------------------------------------------------------
# 1. LOAD: pull raw text out of the PDF, page by page
# ---------------------------------------------------------------------------
def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n".join(pages)


# ---------------------------------------------------------------------------
# 2. CHUNK: split the text into overlapping windows of ~chunk_size words.
#
# Why chunk at all? Two reasons:
#   - Embedding models and LLM context windows have limits.
#   - Retrieval is more precise over small, focused pieces of text than over
#     one giant blob — you want to fetch "the paragraph about X", not the
#     whole document.
#
# Why overlap? So a sentence that gets cut in half at a chunk boundary still
# appears whole in the neighboring chunk.
# ---------------------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap  # step forward, but re-include the overlap
    return chunks


# ---------------------------------------------------------------------------
# 3. EMBED: convert each text chunk into a fixed-length vector such that
# semantically similar text -> vectors that point in a similar direction.
#
# This runs locally (no API key, no cost) using a small open-source model.
# ---------------------------------------------------------------------------
def embed_chunks(chunks: list[str], model: SentenceTransformer) -> np.ndarray:
    return model.encode(chunks, normalize_embeddings=True)  # unit vectors -> cosine sim = dot product


# ---------------------------------------------------------------------------
# 4 & 5. STORE + RETRIEVE: the simplest possible vector database.
#
# A "real" vector DB (FAISS, Pinecone, Chroma...) does the exact same math,
# just faster and at larger scale using smarter indexing structures. For a
# single PDF, a few hundred chunks fit comfortably in memory, so a plain
# numpy array + cosine similarity is the whole "index".
# ---------------------------------------------------------------------------
class VectorStore:
    def __init__(self, chunks: list[str], embeddings: np.ndarray):
        self.chunks = chunks
        self.embeddings = embeddings  # shape: (num_chunks, embedding_dim)

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[str]:
        # embeddings are normalized, so dot product == cosine similarity
        scores = self.embeddings @ query_embedding
        top_indices = np.argsort(scores)[::-1][:top_k]  # highest similarity first
        return [self.chunks[i] for i in top_indices]


# ---------------------------------------------------------------------------
# 6. GENERATE: give the LLM ONLY the retrieved chunks as context, plus the
# question. This is the "augmented" part of retrieval-augmented generation —
# we're grounding the answer in the actual PDF instead of the model's
# training data / memory.
# ---------------------------------------------------------------------------
def generate_answer(client, question: str, context_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_chunks)

    prompt = f"""Answer the question using ONLY the context below, which was retrieved from a PDF.
If the answer isn't in the context, say you don't know — don't make anything up.

Context:
{context}

Question: {question}"""

    response = client.models.generate_content(
        model="gemini-flash-lite-latest",
        contents=prompt,
    )
    return response.text


# ---------------------------------------------------------------------------
# Wiring it all together
# ---------------------------------------------------------------------------
class PDFRagAgent:
    def __init__(self, pdf_path: str, chunk_size: int = 200, overlap: int = 50, top_k: int = 3):
        self.top_k = top_k

        print(f"Loading {pdf_path} ...")
        text = extract_text_from_pdf(pdf_path)

        print("Chunking text ...")
        self.chunks = chunk_text(text, chunk_size, overlap)
        print(f"  -> {len(self.chunks)} chunks")

        print("Loading local embedding model (first run downloads it, ~90MB) ...")
        self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")

        print("Embedding chunks ...")
        embeddings = embed_chunks(self.chunks, self.embed_model)
        self.store = VectorStore(self.chunks, embeddings)

        self.llm_client = Client(api_key=os.environ["GOOGLE_API_KEY"])
        print("Ready.\n")

    def ask(self, question: str) -> str:
        query_embedding = self.embed_model.encode(question, normalize_embeddings=True)
        relevant_chunks = self.store.search(query_embedding, top_k=self.top_k)
        return generate_answer(self.llm_client, question, relevant_chunks)


def main():
    parser = argparse.ArgumentParser(description="Chat with a PDF using RAG.")
    parser.add_argument("pdf_path", help="Path to the PDF file")
    parser.add_argument("--chunk-size", type=int, default=200, help="Words per chunk")
    parser.add_argument("--overlap", type=int, default=50, help="Overlapping words between chunks")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve per question")
    args = parser.parse_args()

    if not os.environ.get("GOOGLE_API_KEY"):
        sys.exit("Set the GOOGLE_API_KEY environment variable first.")

    agent = PDFRagAgent(args.pdf_path, args.chunk_size, args.overlap, args.top_k)

    print("Ask questions about the PDF. Type 'quit' to exit.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue
        answer = agent.ask(question)
        print(f"\nAgent: {answer}\n")


if __name__ == "__main__":
    main()

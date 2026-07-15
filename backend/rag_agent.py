import os
import sys
import argparse
import numpy as np
from pypdf import PdfReader
from google.genai import Client


# ---------------------------------------------------------------------------
# 1. LOAD
# ---------------------------------------------------------------------------
def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    pages = []

    for page in reader.pages:
        pages.append(page.extract_text() or "")

    return "\n".join(pages)


# ---------------------------------------------------------------------------
# 2. CHUNK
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

        start += chunk_size - overlap

    return chunks


# ---------------------------------------------------------------------------
# 3. EMBED
# ---------------------------------------------------------------------------
def embed_chunks(chunks: list[str], client: Client) -> np.ndarray:

    embeddings = []

    for chunk in chunks:

        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=chunk,
        )

        embeddings.append(response.embeddings[0].values)

    embeddings = np.array(embeddings, dtype=np.float32)

    # Normalize -> cosine similarity becomes dot product
    embeddings /= np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True,
    )

    return embeddings


# ---------------------------------------------------------------------------
# 4 & 5. STORE + RETRIEVE
# ---------------------------------------------------------------------------
class VectorStore:

    def __init__(
        self,
        chunks: list[str],
        embeddings: np.ndarray,
    ):
        self.chunks = chunks
        self.embeddings = embeddings

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3,
    ) -> list[str]:

        scores = self.embeddings @ query_embedding

        top_indices = np.argsort(scores)[::-1][:top_k]

        return [self.chunks[i] for i in top_indices]


# ---------------------------------------------------------------------------
# 6. GENERATE
# ---------------------------------------------------------------------------
def generate_answer(
    client: Client,
    question: str,
    context_chunks: list[str],
) -> str:

    context = "\n\n---\n\n".join(context_chunks)

    prompt = f"""
Answer the question using ONLY the context below.

If the answer is not present, reply:

"I don't know based on the provided document."

Context:

{context}

Question:
{question}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

    return response.text


# ---------------------------------------------------------------------------
# RAG Agent
# ---------------------------------------------------------------------------
class PDFRagAgent:

    def __init__(
        self,
        pdf_path: str,
        chunk_size: int = 200,
        overlap: int = 50,
        top_k: int = 3,
    ):

        self.top_k = top_k

        self.client = Client(
            api_key=os.environ["GOOGLE_API_KEY"]
        )

        print(f"Loading {pdf_path}...")

        text = extract_text_from_pdf(pdf_path)

        print("Chunking...")

        self.chunks = chunk_text(
            text,
            chunk_size,
            overlap,
        )

        print(f"Created {len(self.chunks)} chunks.")

        print("Generating Gemini embeddings...")

        embeddings = embed_chunks(
            self.chunks,
            self.client,
        )

        self.store = VectorStore(
            self.chunks,
            embeddings,
        )

        print("Ready.")

    def ask(self, question: str) -> str:

        response = self.client.models.embed_content(
            model="gemini-embedding-001",
            contents=question,
        )

        query_embedding = np.array(
            response.embeddings[0].values,
            dtype=np.float32,
        )

        # Normalize
        query_embedding /= np.linalg.norm(query_embedding)

        relevant_chunks = self.store.search(
            query_embedding,
            top_k=self.top_k,
        )

        return generate_answer(
            self.client,
            question,
            relevant_chunks,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():

    parser = argparse.ArgumentParser(
        description="Chat with a PDF using Gemini-powered RAG."
    )

    parser.add_argument(
        "pdf_path",
        help="PDF file",
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    if not os.environ.get("GOOGLE_API_KEY"):
        sys.exit("GOOGLE_API_KEY is not set.")

    agent = PDFRagAgent(
        args.pdf_path,
        args.chunk_size,
        args.overlap,
        args.top_k,
    )

    print("\nAsk questions. Type 'quit' to exit.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in {"quit", "exit"}:
            break

        if not question:
            continue

        print()

        answer = agent.ask(question)

        print("Agent:", answer)

        print()


if __name__ == "__main__":
    main()
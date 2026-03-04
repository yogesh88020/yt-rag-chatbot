"""
rag_pipeline.py
Core RAG logic: transcript extraction, chunking, embedding, vector store, and QA chain.
"""

import re
import voyageai
import faiss
import numpy as np
from groq import Groq
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain.text_splitter import RecursiveCharacterTextSplitter


# ─────────────────────────────────────────────
# 1. YouTube URL → Video ID
# ─────────────────────────────────────────────

def extract_video_id(url: str) -> str:
    """Extract YouTube video ID from various URL formats."""
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"(?:embed\/)([0-9A-Za-z_-]{11})",
        r"(?:youtu\.be\/)([0-9A-Za-z_-]{11})",
        r"^([0-9A-Za-z_-]{11})$",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError(f"Could not extract video ID from URL: {url}")


# ─────────────────────────────────────────────
# 2. Fetch Transcript
# ─────────────────────────────────────────────

def fetch_transcript(video_id: str) -> str:
    """Fetch and concatenate transcript text for a YouTube video."""
    try:
        ytt_api = YouTubeTranscriptApi()
        fetched = ytt_api.fetch(video_id)
        full_text = " ".join(entry.text for entry in fetched)
        return full_text
    except TranscriptsDisabled:
        raise ValueError("Transcripts are disabled for this video.")
    except NoTranscriptFound:
        raise ValueError("No transcript found. Try a video with captions enabled.")
    except Exception as e:
        raise ValueError(f"Transcript fetch failed: {str(e)}")


# ─────────────────────────────────────────────
# 3. Chunking with LangChain
# ─────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 512, chunk_overlap: int = 64) -> list[str]:
    """Split transcript into overlapping chunks using LangChain."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


# ─────────────────────────────────────────────
# 4. Embeddings with Voyage AI
# ─────────────────────────────────────────────

def embed_texts(texts: list[str], voyage_api_key: str, batch_size: int = 64) -> np.ndarray:
    """
    Embed a list of texts using Voyage AI in batches.
    Returns a (N, dim) float32 numpy array.
    """
    client = voyageai.Client(api_key=voyage_api_key)
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        result = client.embed(batch, model="voyage-3-lite", input_type="document")
        all_embeddings.extend(result.embeddings)

    return np.array(all_embeddings, dtype=np.float32)


def embed_query(query: str, voyage_api_key: str) -> np.ndarray:
    """Embed a single query string using Voyage AI."""
    client = voyageai.Client(api_key=voyage_api_key)
    result = client.embed([query], model="voyage-3-lite", input_type="query")
    return np.array(result.embeddings[0], dtype=np.float32).reshape(1, -1)


# ─────────────────────────────────────────────
# 5. FAISS Vector Store
# ─────────────────────────────────────────────

class FAISSVectorStore:
    """Thin wrapper around FAISS for semantic search."""

    def __init__(self, embeddings: np.ndarray, chunks: list[str]):
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)          # Inner-product (cosine on L2-normed vecs)
        faiss.normalize_L2(embeddings)               # Normalise for cosine similarity
        self.index.add(embeddings)
        self.chunks = chunks

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[str]:
        faiss.normalize_L2(query_embedding)
        distances, indices = self.index.search(query_embedding, top_k)
        return [self.chunks[i] for i in indices[0] if i < len(self.chunks)]


# ─────────────────────────────────────────────
# 6. Groq LLM – Answer Generation
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly based on the provided video transcript context.
- Answer using ONLY the information from the context below.
- If the answer is not found in the context, say: "I couldn't find this in the video."
- Be concise and accurate. Cite relevant details from the transcript when possible.
"""


def generate_answer(
    question: str,
    context_chunks: list[str],
    groq_api_key: str,
    model: str = "llama-3.3-70b-versatile",
) -> str:
    """Send question + retrieved context to Groq and return the answer."""
    client = Groq(api_key=groq_api_key)
    context = "\n\n---\n\n".join(context_chunks)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"CONTEXT FROM VIDEO TRANSCRIPT:\n{context}\n\nQUESTION: {question}",
        },
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        max_tokens=1024,
    )
    return response.choices[0].message.content


# ─────────────────────────────────────────────
# 7. End-to-End Pipeline
# ─────────────────────────────────────────────

def build_vector_store(youtube_url: str, voyage_api_key: str) -> tuple[FAISSVectorStore, str, list[str]]:
    """
    Full pipeline: URL → transcript → chunks → embeddings → FAISS index.
    Returns (vector_store, full_transcript, chunks).
    """
    video_id = extract_video_id(youtube_url)
    transcript = fetch_transcript(video_id)
    chunks = chunk_text(transcript)
    embeddings = embed_texts(chunks, voyage_api_key)
    store = FAISSVectorStore(embeddings, chunks)
    return store, transcript, chunks


def ask_question(
    question: str,
    vector_store: FAISSVectorStore,
    voyage_api_key: str,
    groq_api_key: str,
    top_k: int = 5,
) -> str:
    """RAG query: embed question → retrieve chunks → generate answer."""
    query_vec = embed_query(question, voyage_api_key)
    context_chunks = vector_store.search(query_vec, top_k=top_k)
    return generate_answer(question, context_chunks, groq_api_key)

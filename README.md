# 🎬 YouTube RAG Chatbot

Ask any question about any YouTube video using a full RAG pipeline.

```
YouTube URL → Transcript → Chunks → Voyage AI Embeddings → FAISS → Groq LLM → Answer
```

---

## 🗂 Project Structure

```
yt-rag-chatbot/
├── app.py              # Streamlit UI
├── rag_pipeline.py     # Core RAG logic
├── requirements.txt    # Dependencies
├── .env.example        # API key template
└── README.md
```

---

## ⚙️ Setup Guide

### Step 1 — Clone / Create the Project Folder

```bash
mkdir yt-rag-chatbot && cd yt-rag-chatbot
# Copy all files into this folder
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv venv

# Activate (macOS/Linux)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Get Your API Keys

#### 🔵 Voyage AI (Embeddings)
1. Go to **https://dash.voyageai.com**
2. Sign up / Log in
3. Navigate to **API Keys** → **Create new key**
4. Copy the key (starts with `pa-`)

#### 🟢 Groq (LLM)
1. Go to **https://console.groq.com**
2. Sign up / Log in
3. Navigate to **API Keys** → **Create API Key**
4. Copy the key (starts with `gsk_`)

### Step 5 — Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and fill in your keys:

```env
VOYAGE_API_KEY=pa-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

> 💡 Alternatively, you can paste keys directly into the Streamlit sidebar — no `.env` needed.

### Step 6 — Run the App

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## 🧩 How It Works (RAG Pipeline)

### 1. Transcript Extraction — `youtube_transcript_api`
```python
from youtube_transcript_api import YouTubeTranscriptApi
transcript = YouTubeTranscriptApi.get_transcript(video_id)
text = " ".join(entry["text"] for entry in transcript)
```
Fetches auto-generated or manual captions from YouTube.

---

### 2. Chunking — LangChain `RecursiveCharacterTextSplitter`
```python
from langchain.text_splitter import RecursiveCharacterTextSplitter
splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=64)
chunks = splitter.split_text(text)
```
Splits the transcript into overlapping chunks so context isn't lost at boundaries.

---

### 3. Embeddings — Voyage AI
```python
import voyageai
client = voyageai.Client(api_key=VOYAGE_API_KEY)
result = client.embed(chunks, model="voyage-3-lite", input_type="document")
embeddings = result.embeddings  # list of float vectors
```
Model: **`voyage-3-lite`** — fast and cost-efficient.
For higher accuracy, swap to **`voyage-3`**.

---

### 4. Vector Store — FAISS
```python
import faiss, numpy as np
index = faiss.IndexFlatIP(dim)   # Inner Product = cosine on normalized vecs
faiss.normalize_L2(embeddings)
index.add(embeddings)

# Query
faiss.normalize_L2(query_vec)
distances, indices = index.search(query_vec, k=5)
```

---

### 5. Answer Generation — Groq (Llama 3.3 70B)
```python
from groq import Groq
client = Groq(api_key=GROQ_API_KEY)
response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"}
    ],
)
answer = response.choices[0].message.content
```

---

## 🔧 Configuration Options (Sidebar)

| Setting | Default | Description |
|---------|---------|-------------|
| Top-K chunks | 5 | How many chunks to retrieve per question |
| Chunk size | 512 | Characters per chunk |
| Chunk overlap | 64 | Characters shared between adjacent chunks |

---

## ⚠️ Troubleshooting

| Error | Fix |
|-------|-----|
| `TranscriptsDisabled` | Video has captions disabled — try another video |
| `NoTranscriptFound` | No English captions available |
| `AuthenticationError` | Check your API key in sidebar or `.env` |
| `RateLimitError` | You've hit Voyage AI / Groq rate limits — wait a moment |
| Video ID not found | Make sure it's a valid YouTube URL |

---

## 💡 Tips

- **Best results**: Use videos that have manual captions (not just auto-generated)
- **Long videos**: Increase chunk size to 1024 for longer, denser content
- **Better embeddings**: Upgrade from `voyage-3-lite` to `voyage-3` in `rag_pipeline.py` for higher accuracy
- **Faster model**: Swap to `llama-3.1-8b-instant` in Groq for speed; use `llama-3.3-70b-versatile` for quality

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `youtube-transcript-api` | 0.6.2 | Fetch YouTube transcripts |
| `langchain` | 0.2.16 | Text splitting |
| `faiss-cpu` | 1.8.0 | Vector similarity search |
| `voyageai` | 0.2.3 | Text embeddings |
| `groq` | 0.11.0 | LLM inference |
| `streamlit` | 1.38.0 | Web UI |
| `python-dotenv` | 1.0.1 | Load `.env` file |

"""
app.py
Streamlit frontend for the YouTube RAG Chatbot.
Run with: streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv
from rag_pipeline import build_vector_store, ask_question

load_dotenv()

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="YT RAG Chat",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS – dark cinematic theme
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        background-color: #0d0f14;
        color: #e8eaf0;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #13161e;
        border-right: 1px solid #1f2333;
    }
    section[data-testid="stSidebar"] * { color: #c9ccd8 !important; }

    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        max-width: 900px;
    }

    /* Header */
    .yt-header {
        display: flex;
        align-items: center;
        gap: 14px;
        margin-bottom: 0.25rem;
    }
    .yt-header .icon {
        font-size: 2.4rem;
        line-height: 1;
    }
    .yt-header h1 {
        font-family: 'Space Mono', monospace;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.5px;
        color: #ffffff;
        margin: 0;
    }
    .yt-header h1 span { color: #ff4b4b; }
    .subtitle {
        color: #6b7080;
        font-size: 0.9rem;
        margin-bottom: 2rem;
        margin-left: 58px;
    }

    /* URL input */
    .stTextInput > div > div > input {
        background: #1a1d28 !important;
        border: 1px solid #2b2f42 !important;
        border-radius: 10px !important;
        color: #e8eaf0 !important;
        font-size: 0.95rem;
        padding: 0.65rem 1rem !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: #ff4b4b !important;
        box-shadow: 0 0 0 2px rgba(255,75,75,0.15) !important;
    }

    /* Primary button */
    .stButton > button {
        background: linear-gradient(135deg, #ff4b4b 0%, #ff6b35 100%);
        color: white;
        border: none;
        border-radius: 10px;
        font-family: 'Space Mono', monospace;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        padding: 0.6rem 1.6rem;
        transition: all 0.2s ease;
        width: 100%;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(255,75,75,0.35);
    }

    /* Status / info boxes */
    .status-box {
        background: #1a1d28;
        border: 1px solid #2b2f42;
        border-left: 3px solid #ff4b4b;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        font-size: 0.88rem;
        color: #9ba3b8;
        margin-bottom: 1.2rem;
    }
    .status-box strong { color: #e8eaf0; }

    /* Chat messages */
    .chat-wrap { display: flex; flex-direction: column; gap: 1rem; }
    .msg-user {
        align-self: flex-end;
        background: linear-gradient(135deg, #ff4b4b18, #ff6b3510);
        border: 1px solid #ff4b4b30;
        border-radius: 16px 16px 4px 16px;
        padding: 0.85rem 1.1rem;
        max-width: 75%;
        font-size: 0.93rem;
        color: #f0f2f8;
    }
    .msg-assistant {
        align-self: flex-start;
        background: #1a1d28;
        border: 1px solid #2b2f42;
        border-radius: 16px 16px 16px 4px;
        padding: 0.85rem 1.1rem;
        max-width: 80%;
        font-size: 0.93rem;
        color: #d4d7e3;
        line-height: 1.65;
    }
    .msg-label {
        font-family: 'Space Mono', monospace;
        font-size: 0.7rem;
        letter-spacing: 0.5px;
        margin-bottom: 0.35rem;
        opacity: 0.5;
    }
    .msg-user .msg-label { text-align: right; color: #ff6b35; }
    .msg-assistant .msg-label { color: #7b8cde; }

    /* Chat input */
    .stChatInput > div {
        background: #1a1d28 !important;
        border: 1px solid #2b2f42 !important;
        border-radius: 12px !important;
    }
    .stChatInput textarea {
        color: #e8eaf0 !important;
        font-family: 'DM Sans', sans-serif !important;
    }

    /* Divider */
    hr { border-color: #1f2333; }

    /* Success / error overrides */
    .stAlert { border-radius: 10px; }

    /* Transcript expander */
    .streamlit-expanderHeader {
        background: #1a1d28 !important;
        border: 1px solid #2b2f42 !important;
        border-radius: 10px !important;
        color: #9ba3b8 !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.8rem !important;
    }
    .streamlit-expanderContent {
        background: #13161e !important;
        border: 1px solid #2b2f42 !important;
        border-top: none !important;
        color: #9ba3b8 !important;
        font-size: 0.82rem !important;
        line-height: 1.7 !important;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0d0f14; }
    ::-webkit-scrollbar-thumb { background: #2b2f42; border-radius: 3px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Session State Init
# ─────────────────────────────────────────────
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "transcript" not in st.session_state:
    st.session_state.transcript = ""
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "video_url" not in st.session_state:
    st.session_state.video_url = ""

# ─────────────────────────────────────────────
# Sidebar – API Keys
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔑 API Keys")
    st.markdown("<hr style='margin:0.5rem 0'>", unsafe_allow_html=True)

    voyage_key = st.text_input(
        "Voyage AI Key",
        value=os.getenv("VOYAGE_API_KEY", ""),
        type="password",
        placeholder="pa-xxxxxxxxxxxxxxxx",
        help="Get your key at https://dash.voyageai.com",
    )
    groq_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        placeholder="gsk_xxxxxxxxxxxxxxxx",
        help="Get your key at https://console.groq.com",
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### ⚙️ Settings")
    top_k = st.slider("Context chunks (top-k)", 3, 10, 5, help="Number of transcript chunks to retrieve per question")
    chunk_size = st.slider("Chunk size (tokens)", 256, 1024, 512, step=64)
    chunk_overlap = st.slider("Chunk overlap", 0, 128, 64, step=16)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📚 Stack")
    st.markdown(
        """
        <div style='font-size:0.78rem; color:#6b7080; line-height:2'>
        🎙️ <b>Transcript</b>: youtube-transcript-api<br>
        ✂️ <b>Chunking</b>: LangChain<br>
        🧠 <b>Embeddings</b>: Voyage AI<br>
        🗄️ <b>Vector DB</b>: FAISS<br>
        💬 <b>LLM</b>: Groq (Llama 3.3 70B)
        </div>
        """,
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown(
    """
    <div class="yt-header">
        <span class="icon">🎬</span>
        <h1>YT<span>RAG</span>Chat</h1>
    </div>
    <p class="subtitle">Ask anything about any YouTube video — powered by RAG</p>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Video URL Input
# ─────────────────────────────────────────────
col1, col2 = st.columns([5, 1])
with col1:
    url_input = st.text_input(
        "YouTube URL",
        placeholder="https://www.youtube.com/watch?v=...",
        label_visibility="collapsed",
    )
with col2:
    process_btn = st.button("▶ Process", use_container_width=True)

# ─────────────────────────────────────────────
# Process Video
# ─────────────────────────────────────────────
if process_btn and url_input:
    if not voyage_key or not groq_key:
        st.error("⚠️ Please enter both API keys in the sidebar before processing.")
    else:
        with st.spinner("🔄 Fetching transcript and building vector index…"):
            try:
                store, transcript, chunks = build_vector_store(
                    url_input, voyage_key
                )
                st.session_state.vector_store = store
                st.session_state.transcript = transcript
                st.session_state.chunks = chunks
                st.session_state.video_url = url_input
                st.session_state.chat_history = []
                st.success(f"✅ Ready! Indexed **{len(chunks)} chunks** from the video transcript.")
            except Exception as e:
                st.error(f"❌ {str(e)}")

# ─────────────────────────────────────────────
# Video Info Bar
# ─────────────────────────────────────────────
if st.session_state.vector_store:
    n_chunks = len(st.session_state.chunks)
    n_words = len(st.session_state.transcript.split())
    st.markdown(
        f"""
        <div class="status-box">
            📹 <strong>Video loaded</strong> &nbsp;|&nbsp;
            📝 ~{n_words:,} words transcribed &nbsp;|&nbsp;
            🧩 {n_chunks} chunks indexed &nbsp;|&nbsp;
            🔍 Retrieving top-{top_k} per query
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📄 View raw transcript"):
        st.text(st.session_state.transcript[:4000] + ("…" if len(st.session_state.transcript) > 4000 else ""))

    st.markdown("---")

# ─────────────────────────────────────────────
# Chat Interface
# ─────────────────────────────────────────────
if st.session_state.vector_store:
    st.markdown("### 💬 Ask the video")

    # Render chat history
    if st.session_state.chat_history:
        chat_html = '<div class="chat-wrap">'
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                chat_html += f"""
                <div class="msg-user">
                    <div class="msg-label">YOU</div>
                    {msg["content"]}
                </div>"""
            else:
                chat_html += f"""
                <div class="msg-assistant">
                    <div class="msg-label">ASSISTANT</div>
                    {msg["content"]}
                </div>"""
        chat_html += "</div>"
        st.markdown(chat_html, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

    # Input
    user_question = st.chat_input("Ask a question about the video…")
    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})

        with st.spinner("🤔 Thinking…"):
            try:
                answer = ask_question(
                    user_question,
                    st.session_state.vector_store,
                    voyage_key,
                    groq_key,
                    top_k=top_k,
                )
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": f"⚠️ Error: {str(e)}"}
                )
        st.rerun()

    # Clear chat
    if st.session_state.chat_history:
        if st.button("🗑 Clear chat", use_container_width=False):
            st.session_state.chat_history = []
            st.rerun()

else:
    # Empty state
    st.markdown(
        """
        <div style='text-align:center; padding: 4rem 2rem; color: #3a3f55'>
            <div style='font-size:3.5rem; margin-bottom:1rem'>🎬</div>
            <div style='font-family: Space Mono, monospace; font-size:1rem; margin-bottom:0.5rem; color:#4a5068'>
                Paste a YouTube URL above and hit Process
            </div>
            <div style='font-size:0.85rem'>
                The video transcript will be indexed and you can start chatting.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

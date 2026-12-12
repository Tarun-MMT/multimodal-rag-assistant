import os
import time
import fitz  # PyMuPDF
import chromadb
import streamlit as st
from PIL import Image
from dotenv import load_dotenv
from google import genai

# Page config
st.set_page_config(
    page_title="Multimodal RAG Study Assistant",
    page_icon="📚",
    layout="wide"
)

# Load API Key
load_dotenv(".env")
load_dotenv("chroma_db/.env")

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        # Handle exact match OR accidental trailing space in key name
        for k, v in st.secrets.items():
            if k.strip() == "GEMINI_API_KEY":
                api_key = str(v).strip()
                break
    except Exception as e:
        st.warning(f"Secrets read debug: {e}")

if not api_key:
    st.error(f"GEMINI_API_KEY not found! Keys detected in st.secrets: {list(st.secrets.keys())}")
    st.stop()


client = genai.Client(api_key=api_key)

# Constants & Paths
# Step up one folder from chroma_db/ to Multi Modal Rag/
# Now that app.py is in Multi Modal Rag/, single dirname points directly to the project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(BASE_DIR, "data", "raw_pdfs")
IMG_DIR = os.path.join(BASE_DIR, "data", "page_images")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

MODEL_ID = "gemini-3.5-flash-lite"  # Fast multimodal model verified on your key

# Connect to ChromaDB
@st.cache_resource
def get_collection():
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    return chroma_client.get_or_create_collection(name="study_notes")

collection = get_collection()

def get_embedding(text):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return response.embeddings[0].values

def ingest_pdf_from_path(pdf_path, zoom=1.5):
    pdf_name = os.path.basename(pdf_path)
    doc = fitz.open(pdf_path)
    clean_prefix = os.path.splitext(pdf_name)[0].replace(" ", "_")
    progress = st.sidebar.progress(0, text=f"Indexing {pdf_name}...")
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text").strip()
        
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img_filename = f"{clean_prefix}_page_{page_num + 1}.png"
        img_path = os.path.join(IMG_DIR, img_filename)
        pix.save(img_path)
        
        if not text:
            text = f"[Visual diagram or scanned content from {pdf_name}, Page {page_num + 1}]"
            
        doc_id = f"{clean_prefix}_p{page_num + 1}"
        emb = get_embedding(text)
        collection.upsert(
            ids=[doc_id],
            embeddings=[emb],
            documents=[text],
            metadatas=[{
                "source": pdf_name,
                "page": page_num + 1,
                "image_path": img_path
            }]
        )
        time.sleep(0.35)
        progress.progress((page_num + 1) / len(doc))
    progress.empty()

def ingest_single_pdf(uploaded_file, zoom=1.5):
    pdf_path = os.path.join(PDF_DIR, uploaded_file.name)
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    ingest_pdf_from_path(pdf_path, zoom=zoom)

# --- 12-LINE AUTO-INDEX ON FIRST CLOUD BOOT ---
if collection.count() == 0:
    existing_pdfs = sorted([f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")])
    if existing_pdfs:
        with st.spinner("First-time cloud setup: indexing study PDFs (~40s)..."):
            for fname in existing_pdfs:
                ingest_pdf_from_path(os.path.join(PDF_DIR, fname))
        st.rerun()


def ask_assistant(question, top_k=3, multimodal=True):
    q_emb = get_embedding(question)
    results = collection.query(query_embeddings=[q_emb], n_results=top_k)
    
    retrieved_texts = results["documents"][0]
    retrieved_metas = results["metadatas"][0]
    
    mode_desc = "text AND page images" if multimodal else "extracted text ONLY"
    prompt_parts = [
        f"You are an AI Study Assistant. Answer the student's question using ONLY the provided study note pages ({mode_desc}). "
        "Cite your sources inline like [Filename, Page X]. "
        "If the answer is not present in the provided notes, state clearly that you cannot find it in the uploaded materials.\n\n"
        f"Student Question: {question}\n\nRetrieved Context:\n"
    ]
    
    for text, meta in zip(retrieved_texts, retrieved_metas):
        prompt_parts.append(f"--- Source: {meta['source']} | Page {meta['page']} ---\n{text}\n")
        if multimodal and os.path.exists(meta["image_path"]):
            prompt_parts.append(Image.open(meta["image_path"]))
            
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt_parts
    )
    return response.text, retrieved_metas

# --- SIDEBAR ---
with st.sidebar:
    st.header("📂 Knowledge Base")
    st.metric("Indexed Study Pages", collection.count())
    
    indexed_files = sorted([f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")])
    with st.expander("View Loaded PDFs", expanded=True):
        for f in indexed_files:
            st.write(f"• {f}")
            
    st.divider()
    st.subheader("⚙️ Retrieval Settings")
    top_k = st.slider("Pages to Retrieve (Top-K)", min_value=1, max_value=5, value=3)
    use_multimodal = st.toggle("Enable Multimodal Vision (Page Images)", value=True)
    
    st.divider()
    st.subheader("➕ Add New Study PDF")
    new_pdf = st.file_uploader("Upload a PDF", type=["pdf"])
    if new_pdf and st.button("Index Uploaded PDF"):
        ingest_single_pdf(new_pdf)
        st.success(f"Indexed {new_pdf.name}!")
        st.rerun()

# --- MAIN UI ---
st.title("📚 Multimodal RAG Study & Notes Assistant")
st.caption("Ask questions across your lecture PDFs, tables, formulas, and Python code—grounded with verified page citations.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("🔍 View Cited Source Pages"):
                cols = st.columns(len(msg["sources"]))
                for col, src in zip(cols, msg["sources"]):
                    with col:
                        st.caption(f"**{src['source']}** (Page {src['page']})")
                        if os.path.exists(src["image_path"]):
                            st.image(src["image_path"], use_container_width=True)

# Chat input
if prompt := st.chat_input("Ask a question about your notes (e.g., How does Gini impurity work?)"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    with st.chat_message("assistant"):
        with st.spinner("Searching notes and analyzing page layouts..."):
            answer, sources = ask_assistant(prompt, top_k=top_k, multimodal=use_multimodal)
            st.markdown(answer)
            with st.expander("🔍 View Cited Source Pages", expanded=True):
                cols = st.columns(len(sources))
                for col, src in zip(cols, sources):
                    with col:
                        st.caption(f"**{src['source']}** (Page {src['page']})")
                        if os.path.exists(src["image_path"]):
                            st.image(src["image_path"], use_container_width=True)
                            
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })

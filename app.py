import os
import hashlib
import time
import re 
import fitz  # PyMuPDF
import chromadb
import ntpath
import streamlit as st
from PIL import Image
from dotenv import load_dotenv
from google import genai

# Page config
st.set_page_config(
    page_title="Multimodal RAG Study Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Subtle custom CSS for cleaner badges and tighter padding
st.markdown("""
<style>
    .block-container { padding-top: 2rem; }
    .hero-box {
        background: linear-gradient(135deg, #161B22 0%, #1F2937 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        border: 1px solid #30363D;
        margin-bottom: 1.2rem;
    }
    .hero-title { font-size: 1.85rem; font-weight: 700; margin-bottom: 0.2rem; color: #F0F6FC; }
    .hero-sub { font-size: 0.95rem; color: #9CA3AF; margin-bottom: 0; }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        font-size: 0.78rem;
        font-weight: 600;
        border-radius: 999px;
        background-color: rgba(16, 185, 129, 0.15);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.35);
        margin-right: 0.4rem;
        margin-top: 0.6rem;
    }
</style>
""", unsafe_allow_html=True)

# Load API Key safely (local .env + Streamlit Cloud st.secrets)
load_dotenv(".env")
load_dotenv("chroma_db/.env")

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        for k, v in st.secrets.items():
            if k.strip() == "GEMINI_API_KEY":
                api_key = str(v).strip()
                break
    except Exception:
        api_key = None

if not api_key:
    st.error("GEMINI_API_KEY not found! Add it to .env locally or Streamlit Secrets in the cloud.")
    st.stop()

client = genai.Client(api_key=api_key)

# Constants & Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(BASE_DIR, "data", "raw_pdfs")
IMG_DIR = os.path.join(BASE_DIR, "data", "page_images")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

MODEL_ID = "gemini-3.5-flash-lite"

@st.cache_resource
def get_collection():
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    return chroma_client.get_or_create_collection(
        name="study_notes",
        metadata={"hnsw:space": "cosine"}
    )

collection = get_collection()

def call_with_retry(fn, *args, **kwargs):
    for attempt in range(5):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            err_str = str(e)
            if any(code in err_str for code in ["429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"]):
                wait_sec = 15 * (attempt + 1)
                print(f"Transient API error ({err_str[:40]}...). Waiting {wait_sec}s before retry {attempt + 1}/5...")
                time.sleep(wait_sec)
            else:
                raise e
    raise RuntimeError("Exceeded max retries for transient API errors (429/503).")


def get_embedding(text):
    response = call_with_retry(
        client.models.embed_content,
        model="gemini-embedding-001",
        contents=text,
    )
    return response.embeddings[0].values

def describe_visual_page(img_path: str, pdf_name: str, page_num: int) -> str:
    """Use Gemini Vision to extract OCR text, math formulas, and diagram details from scanned/visual pages."""
    prompt = (
        "You are indexing a scanned or diagram-heavy study note page for semantic search. "
        "Extract ALL visible text verbatim, transcribe any mathematical formulas or tables, "
        "and concisely describe any charts, diagrams, or code shown on this page. "
        "Output plain, information-dense text suitable for vector search indexing."
    )
    with Image.open(img_path) as img:
        response = call_with_retry(
            client.models.generate_content,
            model=MODEL_ID,
            contents=[prompt, img]
        )
    extracted = (response.text or "").strip()
    if extracted:
        return f"[Visual/Scanned Page Content — {pdf_name}, Page {page_num}]\n{extracted}"
    return f"[Visual diagram or scanned content from {pdf_name}, Page {page_num}]"


def ingest_pdf_from_path(pdf_path, dpi=150) -> bool:
    pdf_name = os.path.basename(pdf_path)
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        st.error(f"❌ Failed to open '{pdf_name}': File appears corrupted or unreadable ({e}).")
        return False

    if doc.is_encrypted:
        doc.close()
        st.error(f"🔒 '{pdf_name}' is password-protected. Please upload an unlocked PDF.")
        return False

    if len(doc) == 0:
        doc.close()
        st.warning(f"⚠️ '{pdf_name}' contains 0 pages and was skipped.")
        return False
    with open(pdf_path, "rb") as f_bytes:
        file_hash = hashlib.sha256(f_bytes.read()).hexdigest()[:8]
    clean_prefix = os.path.splitext(pdf_name)[0].replace(" ", "_")
    progress = st.sidebar.progress(0, text=f"Indexing {pdf_name}...")
    
    try:
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text").strip()
            
            pix = page.get_pixmap(dpi=dpi)
            img_filename = f"{clean_prefix}_page_{page_num + 1}.png"
            img_path = os.path.join(IMG_DIR, img_filename)
            pix.save(img_path)
            
            has_raster_images = len(page.get_images(full=True)) > 0
            has_vector_diagrams = len(page.get_drawings()) > 15
            if len(text) < 80 or has_raster_images or has_vector_diagrams:
                visual_summary = describe_visual_page(img_path, pdf_name, page_num + 1)
                text = f"{text}\n\n{visual_summary}".strip()
                time.sleep(0.5)
                
            doc_id = f"{clean_prefix}_{file_hash}_p{page_num + 1}"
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
    except Exception as e:
        st.error(f"❌ Error while processing '{pdf_name}' (Page {page_num + 1}): {e}")
        return False
    finally:
        progress.empty()
        doc.close()
    return True

def ingest_single_pdf(uploaded_file, dpi=150) -> bool:
    pdf_path = os.path.join(PDF_DIR, uploaded_file.name)
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    success = ingest_pdf_from_path(pdf_path, dpi=dpi)
    if not success and os.path.exists(pdf_path):
        os.remove(pdf_path)  # Remove corrupted/encrypted/empty PDF so it doesn't clutter the sidebar
    return success


# Auto-index any unindexed PDFs in PDF_DIR without re-indexing existing ones
# Non-blocking check for unindexed PDFs
all_pdfs = sorted([f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")])
existing_meta = collection.get(include=["metadatas"]) if collection.count() > 0 else {"metadatas": []}
indexed_sources = {
    m["source"] for m in existing_meta.get("metadatas", []) if m and "source" in m
}
unindexed_pdfs = [f for f in all_pdfs if f not in indexed_sources]
if unindexed_pdfs:
    st.warning(f"{len(unindexed_pdfs)} unindexed PDF(s) found.")
    if st.button("⚡ Index Pending PDFs", use_container_width=True):
        for fname in unindexed_pdfs:
            ingest_pdf_from_path(os.path.join(PDF_DIR, fname))
        st.rerun()

def resolve_image_path(stored_path: str) -> str:
    """Resolve stored Windows or Linux image path dynamically relative to local IMG_DIR."""
    filename = ntpath.basename(stored_path)
    return os.path.join(IMG_DIR, filename)

def ask_assistant(question, top_k=3, multimodal=True):
    q_emb = get_embedding(question)
    results = collection.query(query_embeddings=[q_emb], n_results=top_k)
    
    retrieved_texts = results["documents"][0]
    retrieved_metas = results["metadatas"][0]
    
    mode_desc = "text AND page images" if multimodal else "extracted text ONLY"
    prompt_parts = [
        f"You are an AI Study Assistant. Answer the student's question using ONLY the provided study note pages ({mode_desc}). "
        "ALWAYS cite your sources inline using the exact PDF filename like [Filename.pdf, Page X]. "
        "If the answer is not present in the provided notes, state clearly that you cannot find it in the uploaded materials.\n\n"
        f"Student Question: {question}\n\nRetrieved Context:\n"
    ]
    
    enriched_metas = []
    for text, meta in zip(retrieved_texts, retrieved_metas):
        prompt_parts.append(f"--- Source: {meta['source']} | Page {meta['page']} ---\n{text}\n")
        local_img = resolve_image_path(meta["image_path"])
        if multimodal and os.path.exists(local_img):
            prompt_parts.append(Image.open(local_img))
        enriched_metas.append({**meta, "text": text})
            
    response = call_with_retry(
        client.models.generate_content,
        model=MODEL_ID,
        contents=prompt_parts
    )
    return response.text, enriched_metas

def verify_citations(predicted: str, retrieved_docs: list[dict]) -> dict:
    """Verify inline PDF/page citations against retrieved metadata AND lexical claim support."""
    valid_sources = set()
    page_text_map = {}
    for doc in retrieved_docs:
        meta = doc.get("metadata", doc)
        src = str(meta.get("source", "")).strip().lower()
        page = int(meta.get("page", -1))
        txt = str(doc.get("text", doc.get("document", ""))).lower()
        if src and page > 0:
            valid_sources.add((src, page))
            page_text_map[(src, page)] = txt

    pattern = re.compile(
        r"([A-Za-z0-9][^\[\]\n]*?\.pdf)\s*[,|\-:]?\s*(?:page|pg\.?|p\.?)\s*(\d+)",
        flags=re.IGNORECASE,
    )

    verified = 0
    unverified = []
    sentences = re.split(r"(?<=[.!?])\s+", predicted)
    total_matches = 0

    for sent in sentences:
        sent_matches = pattern.findall(sent)
        if not sent_matches:
            continue
        claim_tokens = [
            w for w in re.findall(r"[a-z0-9]{4,}", sent.lower())
            if w not in {"page", "pages", "from", "that", "this", "with", "according"}
        ]
        for raw_file, raw_page in sent_matches:
            total_matches += 1
            pair = (raw_file.strip().lower(), int(raw_page))
            if pair not in valid_sources:
                unverified.append(f"{raw_file.strip()} (Page {raw_page} — not in retrieved top-K)")
            else:
                src_txt = page_text_map.get(pair, "")
                # If page text is available, check lexical overlap with the citing sentence
                if src_txt and claim_tokens:
                    overlap = sum(1 for t in claim_tokens if t in src_txt) / len(claim_tokens)
                    if overlap < 0.15:
                        unverified.append(f"{raw_file.strip()} (Page {raw_page} — low claim overlap)")
                        continue
                verified += 1

    if total_matches == 0:
        return {
            "total_citations": 0,
            "verified_citations": 0,
            "unverified": [],
            "is_valid": False,
        }

    return {
        "total_citations": total_matches,
        "verified_citations": verified,
        "unverified": unverified,
        "is_valid": verified == total_matches,
    }

    if not matches:
        return {
            "total_citations": 0,
            "verified_citations": 0,
            "unverified": [],
            "is_valid": False,
        }

    verified = 0
    unverified = []
    for raw_file, raw_page in matches:
        pair = (raw_file.strip().lower(), int(raw_page))
        if pair in valid_sources:
            verified += 1
        else:
            unverified.append(f"{raw_file.strip()} (Page {raw_page})")

    return {
        "total_citations": len(matches),
        "verified_citations": verified,
        "unverified": unverified,
        "is_valid": verified == len(matches),
    }


# --- SIDEBAR ---
with st.sidebar:
    st.header("📂 Knowledge Base")
    col_m1, col_m2 = st.columns(2)
    indexed_files = sorted([f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")])
    col_m1.metric("Pages", collection.count())
    col_m2.metric("PDFs", len(indexed_files))
    
    with st.expander("📄 Loaded Study Modules", expanded=True):
        for f in indexed_files:
            st.caption(f"• {f}")
            
    st.divider()
    st.subheader("⚙️ Retrieval Controls")
    top_k = st.slider("Top-K Pages Retrieved", min_value=1, max_value=5, value=3)
    use_multimodal = st.toggle("Multimodal Vision (Page PNGs)", value=True)
    
    st.divider()
    st.subheader("➕ Upload New Notes")
    new_pdf = st.file_uploader("Add a PDF", type=["pdf"], label_visibility="collapsed")
    if new_pdf and st.button("Index PDF", use_container_width=True):
        already_exists = os.path.exists(os.path.join(PDF_DIR, new_pdf.name))
        if ingest_single_pdf(new_pdf):
            if already_exists:
                st.info(f"Updated existing index for '{new_pdf.name}' (duplicates prevented via upsert).")
            else:
                st.success(f"Indexed '{new_pdf.name}'!")
            time.sleep(1)
            st.rerun()


        
    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- HERO HEADER ---
# --- HERO HEADER ---
st.markdown(f"""
<div class="hero-box">
    <div class="hero-title">🧠 Multimodal RAG Study & Notes Assistant</div>
    <p class="hero-sub">Query lecture PDFs, tables, math formulas, and Python code with grounded, source-cited answers.</p>
    <span class="badge">ChromaDB Vector Search</span>
    <span class="badge">Gemini Multimodal Vision</span>
    <span class="badge">Recall@3: 92.0%</span>
</div>
""", unsafe_allow_html=True)

# --- ONE-CLICK SAMPLE QUESTIONS ---
st.caption("💡 **Try a sample query:**")
sample_qs = [
    "Compare KNN and Decision Trees on feature scaling and overfitting.",
    "What happens when Logistic Regression threshold changes from 0.5 to 0.7?",
    "Show the MAE, MSE, RMSE, and R² formulas and comparison table."
]
q_cols = st.columns(3)
selected_sample = None
for col, sq in zip(q_cols, sample_qs):
    if col.button(sq, use_container_width=True):
        selected_sample = sq

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "cit_status" in msg and msg["cit_status"]:
            cs = msg["cit_status"]
            if cs["total_citations"] > 0:
                if cs["is_valid"]:
                    st.caption(
                        f"✅ Verified {cs['verified_citations']}/{cs['total_citations']} "
                        "citation(s) against retrieved PDF pages"
                    )
                else:
                    st.warning(
                        f"⚠️ Citation check: {cs['verified_citations']}/{cs['total_citations']} verified. "
                        f"Unmatched: {', '.join(cs['unverified'])}"
                    )
            else:
                st.caption("ℹ️ No explicit `(file.pdf, Page X)` citations detected in response.")
        if "sources" in msg and msg["sources"]:
            with st.expander("🔍 View Cited Source Pages"):
                cols = st.columns(len(msg["sources"]))
                for col, src in zip(cols, msg["sources"]):
                    with col:
                        st.caption(f"**{src['source']}** — Page {src['page']}")
                        local_img = resolve_image_path(src["image_path"])
                        if os.path.exists(local_img):
                            st.image(local_img, use_container_width=True)


# Handle either typed input or clicked sample button
user_input = st.chat_input("Ask any question across your study notes...")
active_prompt = selected_sample or user_input

if active_prompt:
    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)
        
    with st.chat_message("assistant"):
        with st.spinner("Retrieving pages and analyzing layouts..."):
            answer, sources = ask_assistant(active_prompt, top_k=top_k, multimodal=use_multimodal)
            st.markdown(answer)

            # Automated Citation Verification Check
            cit_status = verify_citations(answer, sources)
            if cit_status["total_citations"] > 0:
                if cit_status["is_valid"]:
                    st.caption(
                        f"✅ Verified {cit_status['verified_citations']}/{cit_status['total_citations']} "
                        "citation(s) against retrieved PDF pages"
                    )
                else:
                    st.warning(
                        f"⚠️ Citation check: {cit_status['verified_citations']}/{cit_status['total_citations']} verified. "
                        f"Unmatched: {', '.join(cit_status['unverified'])}"
                    )
            else:
                st.caption("ℹ️ No explicit `(file.pdf, Page X)` citations detected in response.")

            with st.expander("🔍 View Cited Source Pages", expanded=True):
                cols = st.columns(len(sources))
                for col, src in zip(cols, sources):
                    with col:
                        st.caption(f"**{src['source']}** — Page {src['page']}")
                        local_img = resolve_image_path(src["image_path"])
                        if os.path.exists(local_img):
                            st.image(local_img, use_container_width=True)

                            
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "cit_status": cit_status
    })


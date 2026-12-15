# Multimodal RAG Study & Notes Assistant

An end-to-end Retrieval-Augmented Generation (RAG) system that searches across unstructured study materials—including lecture PDFs, structured tables, math formulas, and Python code blocks—and generates grounded answers with automated citation verification and visual page previews.

**Live Interactive Demo:** [Launch App on Streamlit Community Cloud](https://streamlit.app)

---

## Live Application Preview

### 1. Interactive Q&A & Knowledge Base Sidebar
![Multimodal RAG Streamlit UI](demo_ui.png)

### 2. Automated Citation Verification (`8/8 Verified`) & Rendered 150 DPI Page Previews
![Cited Source Pages Preview](demo_citations.png)

### 3. Out-of-Scope Query Refusal Guardrail
![Out-of-Scope Guardrail Test](demo_guardrail.png)

### 4. Dynamic PDF Ingestion & Real-Time Vector Indexing
![Live PDF Upload and Indexing](demo_upload_progress.png)
![Updated Knowledge Base After Ingestion](demo_uploaded_kb.png)


---

## Problem & Motivation
Standard text-only RAG pipelines often scramble structured tables, lose formatting in code blocks, and miss information locked inside visual layouts, while standalone LLMs can generate unsupported claims without verifiable sources. This assistant pairs **Text + Vision-Caption Dense Retrieval (`gemini-embedding-001` + `ChromaDB`)** with **Multimodal Vision-Language Generation (`gemini-3.5-flash-lite`)** so every response is grounded in both extracted text and rendered 150 DPI PDF page images, backed by automated citation verification.

---

## Quantitative Evaluation Benchmark
Evaluated across **2 repeated experimental runs** on a **25-question ground-truth benchmark** manually authored and cross-verified against the Days 24–27 ML curriculum (83 indexed pages across 4 PDF modules):

### 1. Retrieval Ranking & Ablation Metrics (N = 25 Queries)

| Retrieval Method | Recall@3 (95% Wilson CI) | Precision@3* | MRR | nDCG@3 | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Dense Retrieval (`gemini-embedding-001`)** | **92.0%** (75.0%–97.8%) | **30.7%** | **0.8000** | **0.8314** | Exact target page retrieved in Top-3 for 23/25 queries (96.0% Relevant-Content Recall@3) |
| **Sparse BM25 Baseline** | **96.0%** (80.5%–99.3%) | **32.0%** | — | — | Captures exact algebraic symbols (e.g., `Price = 10 + 2x + 3x^2`) |
| **Hybrid RRF (Dense + BM25, k = 60)** | **96.0%** (80.5%–99.3%) | **32.0%** | — | — | Combines semantic matching with exact formula/term recall |

*\*Note on Precision@3: Because each benchmark question maps to a single ground-truth target page within K = 3 retrieved slots, the theoretical upper bound for Precision@3 is 1/3 = 33.3%.*

### 2. End-to-End Answer Generation, Scanned Ablation & Abstention Audit

| Pipeline Mode / Audit | Score / Metric | 95% Wilson CI / Notes |
| :--- | :---: | :--- |
| **Text-Only RAG (Extracted Text, 2 Runs × 25 Qs)** | **96.0% ± 0.0%** | 95% CI: 80.5% – 99.3% (1,304 avg prompt tokens; 2.81 s mean end-to-end latency) |
| **Multimodal RAG (Text + 150 DPI PNGs, 2 Runs × 25 Qs)** | **96.0% ± 0.0%** | McNemar's exact *p* = 1.0000 (4,611 avg prompt tokens; 4.02 s mean end-to-end latency) |
| **Synthetic Scanned PDF Ablation (Q23 Flowchart)** | **100% vs. 0%** | Multimodal RAG scores **1/1** vs. Text-Only **0/1** when native PDF text is stripped |
| **Out-of-Scope Abstention Guardrail (N = 5 Distractors)** | **100.0% (5/5)** | **0% hallucination rate** across unindexed ML topics (LSTM, XGBoost, Transformers, SVM, K-Means) |

![RAG Evaluation Benchmark](evaluation_chart.png)

---

## Architecture & Key Design Decisions

### 1. Text + Vision-Caption Dense Retrieval with Multimodal VLM Generation
Rather than computing raw pixel vectors inside the database, the pipeline separates retrieval and generation into two specialized stages:
* **Ingestion & Vision-Caption Enrichment (150 DPI):** Each PDF page is rendered at **150 DPI** (`page.get_pixmap(dpi=150)`) and parsed for native text via PyMuPDF (`fitz`), with explicit guards for corrupted, password-protected, or zero-page files. For scanned pages (`< 25` extracted characters) or pages containing embedded figures (`page.get_images()`), **Gemini Vision (`gemini-3.5-flash-lite`)** generates a structured transcription of all visible text, equations, tables, and diagrams.
* **Dense Vector Retrieval (`gemini-embedding-001`):** Combined page text and vision captions are embedded into **3,072-dimensional** dense vectors and indexed in **ChromaDB** configured with **Cosine similarity** (`metadata={"hnsw:space": "cosine"}`).
* **Multimodal VLM Answer Generation:** At query time, the Top-K retrieved pages' extracted text **and** corresponding 150 DPI page PNGs are loaded via `PIL.Image` and passed jointly to `gemini-3.5-flash-lite` to inspect layouts, plots, and code blocks during answer synthesis.

### 2. Why Page-Level Indexing Over Fixed-Size Text Chunking?
This system indexes **one full PDF page per ChromaDB document** rather than fixed-token sliding chunks for four reasons:
1. **1-to-1 Visual Grounding:** Every retrieved vector maps directly to a single 150 DPI page image (`image_path`), preventing duplicate image attachments or detached text-to-figure references.
2. **Preservation of Cross-Modal Layouts:** Lecture slides co-locate formulas, variable definitions, code blocks, and comparison tables on one page; arbitrary character chunking splits tables mid-row and separates equations from their context.
3. **Unambiguous Source Citations:** Page-level units produce exact `[Filename.pdf, Page X]` citations that match the side-by-side page previews in the Streamlit UI.
4. **Appropriate Context Density:** Study note pages average 150–450 words—fitting well within `gemini-embedding-001` and Top-K = 3 context windows *(with the trade-off that dense, multi-column 1,000+ word textbook pages would benefit from layout-aware sub-page chunking)*.

### 3. Deduplication, Persistence, Fault Tolerance & Citation Verification
* **Idempotent Duplicate-Document Handling:** Every page receives a deterministic ID (`{sanitized_pdf_name}_p{page_number}`) and is written via `collection.upsert(...)`, updating existing records in place without duplicating vectors on re-upload.
* **Persistent Disk Storage & Caching:** `chromadb.PersistentClient(path="chroma_db")` persists vectors across sessions. On boot, `app.py` checks `if collection.count() == 0:` to skip redundant re-embedding, and `@st.cache_resource` caches the database client across UI reruns.
* **Transient API Fault Tolerance (`call_with_retry`):** All embedding and generation calls are wrapped in a 5-attempt progressive backoff handler (`15s`–`75s`) catching HTTP `429` (`RESOURCE_EXHAUSTED`) and `503` (`UNAVAILABLE`) errors while surfacing non-transient errors immediately.
* **Automated Citation Verification & Strict Judge:** Every generated response is parsed via Unicode-safe regex (`verify_citations`) to confirm that all inline `[Filename.pdf, Page X]` citations match the exact source PDFs and page numbers returned by ChromaDB. In `_evaluation.ipynb`, the LLM-as-a-Judge grader enforces exact `'1'`/`'0'` matching (`re.fullmatch`) to eliminate substring false positives.

---

## Tech Stack
* **Document Parsing & Rendering:** `PyMuPDF` (`fitz`), `Pillow`
* **Embeddings & Vector Store:** `gemini-embedding-001` (`3,072`-d), `ChromaDB` (`hnsw:space="cosine"`)
* **Multimodal Generation:** `gemini-3.5-flash-lite` (`google-genai` SDK)
* **Evaluation & Frontend:** `Pandas`, `NumPy`, `Matplotlib`, `Streamlit`

---

## Privacy, Retention & Deployment Requirements
* **Data Privacy & File Retention:** Uploaded PDFs are saved locally to `data/raw_pdfs/`, rendered to `data/page_images/`, and indexed in `chroma_db/`. Page text and PNG images are transmitted over HTTPS to Google's Gemini API for embedding and inference. On public Streamlit Community Cloud instances, uploaded files persist in ephemeral container storage until container restart—**do not upload confidential, PII, or proprietary restricted files** to the public demo.
* **System & Resource Requirements:**
  * **Local:** Python `3.10+` (tested on `3.11`), `< 500 MB` RAM (no local GPU or PyTorch required), `~50–150 MB` disk space, and a valid `GEMINI_API_KEY`.
  * **Cloud:** Runs within Streamlit Community Cloud's **1 GB RAM / 1 vCPU** free tier.

---

## Implemented Features vs. Planned Future Work
* **Implemented & Verified:** Page-level ingestion at 150 DPI, Gemini Vision OCR/diagram captioning for scanned/image-bearing pages, corrupted/encrypted PDF validation, `3,072`-d `cosine` ChromaDB indexing with `upsert` deduplication, `429`/`503` retry backoff, live regex citation verification, and 25-question statistical evaluation.
* **Planned Future Enhancements:** Integrating Hybrid Dense + BM25 Reciprocal Rank Fusion into live `app.py` retrieval, content-hash (`SHA-256`) deduplication across renamed files, sidebar metadata filtering (`where={"source": ...}`), and multi-evaluator human benchmarking on handwritten/degraded scans.

---

## How to Reproduce & Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com
cd multimodal-rag-assistant
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Your Gemini API Key
Create a `.env` file in the project root and add your API key from [Google AI Studio](https://google.com):
```env
GEMINI_API_KEY=your_api_key_here
```

### 4. Build the Vector Index (First-Time Setup)
Open `_ingestion_and_rag.ipynb` and run **Cells 1–3** to parse the PDFs in `data/raw_pdfs/`, render 150 DPI page images to `data/page_images/`, and populate `chroma_db/`.

### 5. Launch the Interactive Web App
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser to ask questions, toggle Multimodal Vision on/off, upload new PDFs, and inspect verified PDF page citations side-by-side.


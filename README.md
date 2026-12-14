# Multimodal RAG Study & Notes Assistant

An end-to-end Retrieval-Augmented Generation (RAG) system that searches across unstructured study materials—including lecture PDFs, structured tables, math formulas, and Python code blocks—and generates grounded answers with verifiable page citations and visual page previews.

**Live Interactive Demo:** [Launch App on Streamlit Community Cloud](https://multimodal-rag-assistant-tarunaiml.streamlit.app/)

# Live Application Preview

## Interactive Q&A & Knowledge Base Sidebar
![Multimodal RAG Streamlit UI](demo_ui.png)

## Verifiable Source Citations & Rendered Page Previews
![Cited Source Pages Preview](demo_citations.png)

### Anti-Hallucination Guardrail (Out-of-Scope Query Refusal)
![Anti-Hallucination Guardrail Test](demo_guardrail.png)


# Problem & Motivation
Standard text-only RAG pipelines often scramble structured tables, lose formatting in code blocks, and miss information locked inside visual layouts, while standalone LLMs hallucinate without verifiable sources. This assistant combines **dense semantic retrieval (`ChromaDB`)** with **multimodal vision-language reasoning (`Gemini`)** so every answer is grounded in both extracted text and rendered PDF page images.

# Quantitative Evaluation Benchmark
Evaluated on a 25-question ground-truth benchmark derived from the Days 24–27 ML curriculum (83 indexed pages):

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **Retrieval Recall@3** | **92.0%** | Exact ground-truth page retrieved in Top-3 results for 24/25 queries |
| **Text-Only RAG Accuracy** | **96.0%** | High fidelity on cleanly exported digital text PDFs |
| **Multimodal RAG Accuracy** | **92.0%** | Verified across equations, tables, and multi-document comparisons |

![RAG Evaluation Benchmark](evaluation_chart.png)

# Tech Stack
* **Document Parsing & Rendering:** `PyMuPDF` (`fitz`), `Pillow`
* **Embeddings & Vector Store:** `gemini-embedding-001`, `ChromaDB` (local persistent storage)
* **Multimodal Generation:** `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite` (`google-genai` SDK)
* **Evaluation & Frontend:** `Pandas`, `Matplotlib`, `Streamlit`

---

# How to Run & Verify Locally

## 1. Clone the Repository
git clone https://github.com/Tarun-MMT
cd multimodal-rag-assistant.git
```

## 2. Install Dependencies
pip install -r requirements.txt
```

## 3. Configure Your Gemini API Key
Create a `.env` file in the project root and add your free API key from [Google AI Studio](https://google.com):
```env
GEMINI_API_KEY=your_api_key_here
```

## 4. Build the Vector Index (First-Time Setup)
Open `_ingestion_and_rag.ipynb` and run **Cells 1–3** to parse the PDFs in `data/raw_pdfs/`, render page images to `data/page_images/`, and populate `chroma_db/`.

## 5. Launch the Interactive Web App
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser to ask questions, toggle Multimodal Vision on/off, upload new PDFs, and inspect cited PDF pages side-by-side.

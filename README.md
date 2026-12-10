# HR Leave Policy RAG Chatbot

An end-to-end Retrieval-Augmented Generation (RAG) chatbot built with **Python**, **Google Gemini API**, **PostgreSQL (`pgvector`) on Neon**, and **FastAPI**. It answers employee queries strictly based on company leave policy documents (`Leave_Rules.pdf`).

## Tech Stack
- **LLM & Embeddings:** Google Gemini (`gemini-3.5-flash-lite` & `gemini-embedding-001`)
- **Vector Database:** PostgreSQL with `pgvector` (hosted on Neon)
- **Backend & Web UI:** FastAPI, Uvicorn, HTML/JS
- **PDF Parsing:** `pypdf`

## Project Structure
- `main.py` — Extracts text from `Leave_Rules.pdf`, chunks it, generates 3072-dim embeddings, and stores them in `pgvector`.
- `chat.py` — Performs cosine similarity search (`<=>`) and generates grounded HR responses via CLI.
- `api.py` & `index.html` — FastAPI REST endpoint (`POST /chat`) and web chat interface.

## Setup & Run
1. Clone the repo and create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt# rag-pdf-chatbot

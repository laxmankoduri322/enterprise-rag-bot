# Enterprise AI Document Assistant (RAG Chatbot)

A Retrieval-Augmented Generation (RAG) web application that answers questions strictly from uploaded company PDFs and manuals with page-level source citations.

## Live Demo
- **App URL:** https://your-live-app-url.streamlit.app

## Tech Stack
- **Frontend:** Streamlit
- **Orchestration:** LangChain (LCEL)
- **LLM:** Google Gemini 2.5 Flash
- **Embeddings:** Hugging Face (`sentence-transformers/all-MiniLM-L6-v2`)
- **Vector Store:** FAISS (CPU)

## Key Features
- Multi-PDF ingestion with recursive character chunking (`chunk_size=1000`, `chunk_overlap=200`)
- Local Hugging Face embeddings to eliminate embedding API rate limits
- Strict context-grounded prompting to prevent hallucinations
- Expandable source citations displaying exact document names and page numbers

## Run Locally
1. Clone the repository and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create a `.env` file with your Gemini API key:
   ```env
   GOOGLE_API_KEY=your_api_key_here
   ```
3. Start the application:
   ```bash
   streamlit run app.py
   ```
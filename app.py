
import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables from .env (if present)
load_dotenv()

# --- Page Configuration ---
st.set_page_config(
    page_title="Enterprise AI Document Assistant",
    page_icon="🏢",
    layout="wide",
)

st.title("🏢 Enterprise AI Document Assistant")
st.caption("Ask questions strictly grounded in your uploaded company PDFs and manuals.")

# --- Initialize Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# --- Sidebar: API Key & Document Upload ---
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input(
        "Google Gemini API Key",
        type="password",
        value=os.getenv("GOOGLE_API_KEY", ""),
        help="Get your key from Google AI Studio.",
    )

    st.divider()
    st.header("📂 Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload Company PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process Documents", type="primary", use_container_width=True):
        if not api_key:
            st.error("Please enter your Gemini API key first.")
        elif not uploaded_files:
            st.warning("Please upload at least one PDF file.")
        else:
            with st.spinner("Indexing documents (downloading embedding model on first run)..."):
                all_docs = []
                for uploaded_file in uploaded_files:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name

                    try:
                        loader = PyPDFLoader(tmp_path)
                        docs = loader.load()
                        for doc in docs:
                            doc.metadata["source_file"] = uploaded_file.name
                        all_docs.extend(docs)
                    finally:
                        os.remove(tmp_path)

                # Split text into overlapping chunks
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200,
                )
                chunks = text_splitter.split_documents(all_docs)

                # Local Hugging Face embeddings (free, unlimited chunks, no 429 quota errors)
                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
                st.session_state.vector_store = FAISS.from_documents(chunks, embeddings)
                st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} file(s).")

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Display Chat History ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("📄 View Source Citations"):
                for src in message["sources"]:
                    st.markdown(f"- **{src['file']}** (Page {src['page']})")

# --- Chat Input & RAG Execution ---
if prompt := st.chat_input("Ask a question about your uploaded documents..."):
    if not api_key:
        st.error("Please enter your Gemini API key in the sidebar.")
    elif st.session_state.vector_store is None:
        st.warning("Please upload and process at least one PDF in the sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                retriever = st.session_state.vector_store.as_retriever(
                    search_kwargs={"k": 4}
                )
                retrieved_docs = retriever.invoke(prompt)

                context_text = "\n\n---\n\n".join(
                    f"[Source: {doc.metadata.get('source_file', 'Unknown')}, Page {doc.metadata.get('page', 0) + 1}]\n{doc.page_content}"
                    for doc in retrieved_docs
                )

                rag_prompt = ChatPromptTemplate.from_messages([
                    (
                        "system",
                        "You are an enterprise AI assistant. Answer the user's question STRICTLY "
                        "using the provided context below. If the answer is not in the context, "
                        "respond with: 'I could not find that information in the uploaded documents.' "
                        "Do not fabricate facts.\n\nContext:\n{context}",
                    ),
                    ("human", "{question}"),
                ])

                llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    temperature=0,
                    google_api_key=api_key,
                )

                chain = rag_prompt | llm | StrOutputParser()
                answer = chain.invoke({"context": context_text, "question": prompt})

                st.markdown(answer)

                unique_sources = []
                seen = set()
                for doc in retrieved_docs:
                    file_name = doc.metadata.get("source_file", "Unknown")
                    page_num = doc.metadata.get("page", 0) + 1
                    key = (file_name, page_num)
                    if key not in seen:
                        seen.add(key)
                        unique_sources.append({"file": file_name, "page": page_num})

                if unique_sources:
                    with st.expander("📄 View Source Citations"):
                        for src in unique_sources:
                            st.markdown(f"- **{src['file']}** (Page {src['page']})")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": unique_sources,
                })
import os
import re
import shutil
import streamlit as st
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate

# ---------------- CONFIG ----------------
PDFS_DIR = "pdfs/"
FAISS_DB_PATH = "vectorstore/db_faiss"
LLM_MODEL = "deepseek-r1-distill-llama-70b"   # via Groq

custom_prompt_template = """
Use ONLY the provided context to answer the question.
If the answer is not in the context, say "I don't know" — do not make up an answer.

Question: {question} 
Context: {context} 
Answer:
"""

# ---------------- HELPERS ----------------
def upload_pdf(file):
    file_path = os.path.join(PDFS_DIR, file.name)
    os.makedirs(PDFS_DIR, exist_ok=True)
    with open(file_path, "wb") as f:
        f.write(file.getbuffer())
    return file_path

def load_pdf(file_path):
    loader = PDFPlumberLoader(file_path)
    return loader.load()

def create_chunks(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=100,
        add_start_index=True
    )
    return text_splitter.split_documents(documents)

def get_embedding_model():
    # ✅ Free HuggingFace model
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def create_vector_store(text_chunks):
    faiss_db = FAISS.from_documents(text_chunks, get_embedding_model())
    return faiss_db

def retrieve_docs(faiss_db, query):
    return faiss_db.similarity_search(query, k=5)

def get_context(docs):
    return "\n\n".join([doc.page_content for doc in docs])

def extract_think_content(response_text: str) -> str:
    """Extract content inside <think>...</think>"""
    match = re.search(r"<think>(.*?)</think>", response_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return response_text.strip()

def format_text(text: str) -> str:
    """
    Replace literal \n with real line breaks
    so Streamlit and console show it correctly.
    """
    return text.replace("\\n", "\n")

def answer_query(docs, model, query):
    context = get_context(docs)
    prompt = ChatPromptTemplate.from_template(custom_prompt_template)
    chain = prompt | model
    raw_response = chain.invoke({"question": query, "context": context})
    
    # Handle if it's a dict or string
    if isinstance(raw_response, dict) and "content" in raw_response:
        response_text = raw_response["content"]
    else:
        response_text = str(raw_response)

    # Extract and format text
    return format_text(extract_think_content(response_text))

# ---------------- STREAMLIT UI ----------------
st.set_page_config(page_title="AI Lawyer 📚", page_icon="⚖️", layout="centered")
st.sidebar.title("⚡ Welcome to AI Lawyer")
st.sidebar.markdown("Upload a PDF and ask legal questions.\n\n")

st.markdown("<h1 style='text-align: center; color: #4B8BBE;'>⚖️ AI Lawyer Assistant</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #555;'>Upload your legal PDF and get instant answers!</p>", unsafe_allow_html=True)

# session state
if "faiss_db" not in st.session_state:
    st.session_state.faiss_db = None

uploaded_file = st.file_uploader("📄 **Upload PDF Document**", type="pdf")

if uploaded_file:
    st.success(f"Uploaded: {uploaded_file.name}")

    if st.session_state.faiss_db is None:
        # ❌ Delete old FAISS cache if wrong dimensions
        if os.path.exists(FAISS_DB_PATH):
            shutil.rmtree(FAISS_DB_PATH)

        with st.spinner("📑 Processing PDF (only once)..."):
            file_path = upload_pdf(uploaded_file)
            documents = load_pdf(file_path)
            text_chunks = create_chunks(documents)

            # ✅ Build FAISS with HuggingFace embeddings
            st.session_state.faiss_db = create_vector_store(text_chunks)
            st.session_state.faiss_db.save_local(FAISS_DB_PATH)

        st.success("✅ PDF processed successfully!")

user_query = st.text_area("💬 **Enter your prompt:**", height=150, placeholder="Ask anything from the document!")

if st.button("🚀 Ask AI Lawyer"):
    if uploaded_file and user_query:
        with st.spinner("🤖 Thinking..."):
            llm_model = ChatGroq(model=LLM_MODEL)
            retrieved_docs = retrieve_docs(st.session_state.faiss_db, user_query)
            response = answer_query(retrieved_docs, llm_model, user_query)

        st.chat_message("user").write(user_query)
        st.chat_message("AI Lawyer").write(response)
    else:
        st.error("🚫 Please upload a PDF and enter a question.")

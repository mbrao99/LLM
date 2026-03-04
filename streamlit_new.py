import streamlit as st
import os
import shutil
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
# from openai import OpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Page Configuration
st.set_page_config(page_title="Finance RAG Analyst", layout="wide")
st.title("📂 Financial Document RAG Assistant")

# 2. Sidebar for API Keys and Settings
with st.sidebar:
    st.header("⚙️ Settings")
    
    openai_api_key = st.text_input("API Key", type="password", value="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")
    base_url = st.text_input("Base URL", value="https://openrouter.ai/api/v1")
    model = st.text_input("Model Name", value="arcee-ai/trinity-large-preview:free")
    
    st.divider()
    st.info("This app uses HuggingFace for local embeddings and supports multiple document types.")
    st.divider()
    st.subheader("📁 Chunking Strategy")
    chunking = st.selectbox(
        "Choose how to split documents into chunks:",
        options=[
            "RecursiveCharacterTextSplitter (default)",
            "Simple Character Splitter",
            "Sentence Splitter"
        ]
    )
    st.divider()
    st.subheader("🧹 Database Management")
    
    if st.button("🗑️ Clear Everything & Fresh Start", key="clear_button", use_container_width=True):
        # Clear Chroma database
        if os.path.exists("./chroma_db_streamlit"):
            shutil.rmtree("./chroma_db_streamlit")
        
        # Clear temporary files
        for file in os.listdir("."):
            if file.startswith("temp_"):
                try:
                    os.remove(file)
                except:
                    pass
        
        # Reset session state
        st.session_state.vector_db = None
        st.session_state.chat_history = []
        st.session_state.uploaded_files = []
        
        st.success("✅ Everything cleared! Ready for fresh start.")

# 3. Initialize Session State (To keep data across reruns)
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

# 3.5 Document Loader Function
def load_documents(uploaded_files):
    """Load documents from various file types"""
    all_docs = []
    for uploaded_file in uploaded_files:
        file_ext = uploaded_file.name.split('.')[-1].lower()
        
        try:
            if file_ext == 'pdf':
                # Save and load PDF
                with open(f"temp_{uploaded_file.name}", "wb") as f:
                    f.write(uploaded_file.getbuffer())
                loader = PyPDFLoader(f"temp_{uploaded_file.name}")
                docs = loader.load()
                all_docs.extend(docs)
                st.write(f"✓ Loaded {len(docs)} pages from {uploaded_file.name}")
                
            elif file_ext == 'txt':
                # Load TXT file
                text_content = uploaded_file.read().decode('utf-8')
                from langchain_core.documents import Document
                doc = Document(page_content=text_content, metadata={"source": uploaded_file.name})
                all_docs.append(doc)
                st.write(f"✓ Loaded text from {uploaded_file.name}")
                
            elif file_ext in ['doc', 'docx']:
                # Load DOCX file
                try:
                    from docx import Document as DocxDocument
                    from langchain_core.documents import Document
                    
                    # Save and load DOCX
                    with open(f"temp_{uploaded_file.name}", "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    docx_doc = DocxDocument(f"temp_{uploaded_file.name}")
                    text_content = "\n".join([para.text for para in docx_doc.paragraphs])
                    doc = Document(page_content=text_content, metadata={"source": uploaded_file.name})
                    all_docs.append(doc)
                    st.write(f"✓ Loaded {uploaded_file.name}")
                except ImportError:
                    st.warning(f"⚠️ python-docx not installed. Install it to support .docx files.")
            else:
                st.warning(f"⚠️ Unsupported file type: {file_ext}")
        except Exception as e:
            st.error(f"Error loading {uploaded_file.name}: {str(e)}")
    
    return all_docs

# 4. File Upload Section
st.subheader("📄 Upload Documents")
uploaded_files = st.file_uploader(
    "Upload PDF, TXT, or DOCX files", 
    type=["pdf", "txt", "doc", "docx"],
    accept_multiple_files=True
)

if uploaded_files and openai_api_key:
    if st.button("Index Documents", key="index_button"):
        with st.status("Indexing documents...", expanded=True) as status:
            # Load all documents
            st.write("Loading documents...")
            all_docs = load_documents(uploaded_files)
            
            if all_docs:
                st.write(f"Total documents loaded: {len(all_docs)}")
                
                # Split documents
                st.write("Splitting documents...")
                if chunking == "Simple Character Splitter":
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
                elif chunking == "Sentence Splitter":
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100, separators=["\n\n", "\n", ".", " "])
                else:
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
                chunks = text_splitter.split_documents(all_docs)
                st.write(f"Split into {len(chunks)} chunks.")
                
                # Create Embeddings and Vector Store
                st.write("Creating embeddings...")
                embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
                st.session_state.vector_db = Chroma.from_documents(
                    documents=chunks, 
                    embedding=embeddings,
                    persist_directory="./chroma_db_streamlit"
                )
                st.session_state.uploaded_files = [f.name for f in uploaded_files]
                status.update(label="Indexing Complete!", state="complete", expanded=False)
                st.success("Documents ready for analysis.")
            else:
                st.error("No documents were loaded. Please check the file formats.")

# 5. Chat Interface
st.divider()

if st.session_state.vector_db:
    st.subheader("💬 Chat with Your Documents")
    
    # Display loaded files
    if st.session_state.uploaded_files:
        with st.expander("📋 Loaded Documents", expanded=False):
            for fname in st.session_state.uploaded_files:
                st.write(f"✓ {fname}")
    
    # Setup the RAG Chain
    llm = ChatOpenAI(
        model_name=model,
        api_key=openai_api_key,
        base_url=base_url,
        temperature=0
    )

    # llm = OpenAI(
    #     model_name=model,
    #     base_url=base_url,
    #     api_key=openai_api_key,
    #     temperature=0
    # )
    
    # Create prompt template
    prompt = ChatPromptTemplate.from_template(
        """Answer the question based on the provided context:

{context}

Question: {input}

Answer:"""
    )
    
    # Create retrieval chain using LCEL
    retriever = st.session_state.vector_db.as_retriever()
    qa_chain = (
        {"context": retriever, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # User Input
    user_query = st.chat_input("Ask a question about the document...")

    if user_query:
        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        
        # Get AI Response
        with st.spinner("Analyzing..."):
            answer = qa_chain.invoke(user_query)
            
            # Retrieve source documents separately
            sources = retriever.invoke(user_query)
            
            # Format sources for display
            source_info = "\n\n**Sources:**\n" + "\n".join(
                [f"- Page {doc.metadata.get('page')}" for doc in sources]
            )
            full_response = answer + source_info
            
            st.session_state.chat_history.append({"role": "assistant", "content": full_response})

    # Display Chat History
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

else:
    st.warning("Please upload a PDF and provide an API key to start.")
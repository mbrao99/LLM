	 	 	 	
import os
from langchain_community.document_loaders import UnstructuredPDFLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
# from langchain_openai import ChatOpenAI
from openai import OpenAI
# from langchain.chains import RetrievalQA

# 1. DEFINE FILE PATHS
# Assume these files are in your current directory
files = ["C:\\Users\\wwwbh\\Downloads\\Methodology_KFTX.pdf"]

all_docs = []
# 2. LOAD DOCUMENTS (Handling Tables & Text)
for file_path in files:
    if file_path.endswith(".pdf"):
        # strategy="hi_res" is best for identifying tables specifically
        loader = UnstructuredPDFLoader(file_path, mode="single", strategy="hi_res")
    else:	 	 	 	
        loader = UnstructuredWordDocumentLoader(file_path, mode="elements")
	 	 	 	
all_docs.extend(loader.load())
	 	 	 	
print(f"Loaded {len(all_docs)} elements (tables/text blocks) from 4 files.")


# 3. CHUNKING
# We use a slightly larger chunk size to keep tables whole if possible
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=100
)
chunks = text_splitter.split_documents(all_docs)
	 	 	 	
# 4. EMBEDDING & STORAGE
# We use a local HuggingFace model for embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Create the vector database in a local folder
vector_db = Chroma.from_documents(
    documents=chunks, 
    embedding=embeddings, 
    persist_directory="./finance_rag_db"
)

# 5. THE RAG CHAIN (Retrieval + LLM)
# Replace 'YOUR_API_KEY' with your actual OpenAI key
# client = ChatOpenAI(model_name="gpt-4o", temperature=0, openai_api_key="YOUR_API_KEY")
client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key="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",
)
# Create a chain that: 
# 1. Takes a question -> 2. Finds chunks in Chroma -> 3. Sends both to LLM
# rag_chain = RetrievalQA.from_chain_type(
#     llm=client,
#     chain_type="stuff",
#     retriever=vector_db.as_retriever(search_kwargs={"k": 3}),
#     return_source_documents=True
# )

# # 6. EXECUTION
# query = "What is the total revenue mentioned across all reports and which page is it on?"
# response = rag_chain.invoke({"query": query})

# print("\n--- AI RESPONSE ---")
# print(response["result"])

# print("\n--- SOURCES USED ---")
# for doc in response["source_documents"]:
#     print(f"Source: {doc.metadata.get('source')} | Page: {doc.metadata.get('page_number')}")

######################################################
# 6. EXECUTION
query = "What is the total revenue mentioned across all reports and which page is it on?"

# Retrieve relevant documents
retriever = vector_db.as_retriever(search_kwargs={"k": 3})
source_documents = retriever.invoke(query)

# Format context from retrieved docs
context = "\n".join([doc.page_content for doc in source_documents])

# Create prompt and call LLM
prompt = f"""You are a financial analyst.

Question: {query}

Context:
{context}

Answer based only on the context provided."""

response = client.chat.completions.create(
  model="arcee-ai/trinity-large-preview:free",
  messages=[{"role": "user", "content": prompt}]
)

print("\n--- AI RESPONSE ---")
print(response.choices[0].message.content)

print("\n--- SOURCES USED ---")
for doc in source_documents:
    print(f"Source: {doc.metadata.get('source')} | Page: {doc.metadata.get('page_number')}")


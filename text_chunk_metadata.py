from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Setup our "Math Translator"
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 2. Creating Documents with "Page Number" Metadata
# In a real app, you'd get these from your PDF loader
docs = [
    Document(page_content="The revenue for Q1 was $10M.", 
        metadata={"source": "annual_report.pdf", "page": 1}),
    Document(page_content="The net profit margin reached 15%.", 
        metadata={"source": "annual_report.pdf", "page": 2}),
    Document(page_content="Risk factors include global supply chain issues.The profit reached 1%.", 
        metadata={"source": "annual_report.pdf", "page": 15}  )]
# 3. Store them in the "Smart Filing Cabinet" (ChromaDB)
vector_db = Chroma.from_documents(docs, embeddings)

# 4. Search and Retrieve the Reference
query = "Tell me about the profit and profit margin."

# We search for the top relevant chunk
results = vector_db.similarity_search(query, k=10)

for doc in results:
    # Here is how you generate the reference!
    text = doc.page_content
    page_num = doc.metadata.get("page")
    source_file = doc.metadata.get("source")
    
    print(f"AI Answer: {text}")
    print(f"Reference: Source: {source_file} (Page {page_num})")

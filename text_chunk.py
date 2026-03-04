import os 
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_community.vectorstores import Chroma 
from langchain_core.documents import Document
from openai import OpenAI

# 1. THE DATA: A long financial narrative 
long_text = """ The Corporation's total revenue for fiscal year 2025 was $50 billion, a 10% increase from 2024. This growth was primarily driven by the cloud computing sector and high-interest rate environments benefiting the banking arm. However, risk factors include volatile energy prices in Europe and potential regulatory changes regarding AI data privacy. The debt-to-equity ratio remains stable at 1.5. The board has approved a $2 billion share buyback program starting Q3. """

# 2. CHUNKING: Breaking the text into manageable pieces 
# We use overlap so we don't cut a sentence's context in half. 
text_splitter = RecursiveCharacterTextSplitter( chunk_size=150, chunk_overlap=20, separators=["\n\n", "\n", ".", " "] )
# Create Document objects (which hold text + metadata)
metadata = {
    "source": "Financial Report 2025",
    "document_type": "earnings_report",
    "year": 2025,
    "company": "The Corporation"
}
chunks = text_splitter.create_documents([long_text], metadatas=[metadata])

print(f"Created {len(chunks)} chunks from the original text.")

# 3. EMBEDDING: Choosing the "Math Translator"
# HuggingFaceEmbeddings runs locally on your laptop (free & private)
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 4. STORAGE: Saving to ChromaDB
# This creates a folder named 'finance_db' to store your data permanently
vector_db = Chroma.from_documents( documents=chunks, embedding=embedding_model, ) #persist_directory="./finance_db" 

print("Data successfully stored in ChromaDB.")
# 5. TESTING: Retrieval
query = "What is the status of the share purchase program?"
docs = vector_db.similarity_search(query, k=10)


PROMPT_TEMPLATE = f"""
You are a senior investment analyst.

Task: {query}

Context:
{docs}

Constraints:
- Be concise.
- Use clear headings.
- Avoid any advice that would be considered personalized investment advice.

Output format:
{output_format}
""".strip()

client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key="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",
)

completion = client.chat.completions.create(
  model="arcee-ai/trinity-large-preview:free",
  messages=[
    {
      "role": "user",
      "content": PROMPT_TEMPLATE
    }
  ]
)

print(completion.choices[0].message.content)

# for doc in docs:
#     # Here is how you generate the reference!
#     text = doc.page_content
#     document_type = doc.metadata.get("document_type")
#     source_file = doc.metadata.get("source")
#     year = doc.metadata.get("year")
    
#     print(f"AI Query: {query}")
#     print(f"AI Answer: {text}")
#     print(f"Reference: Source: {source_file} (Year: {year}, Document Type: {document_type})")


from sentence_transformers import SentenceTransformer  # You might need to run: pip install sentence-transformers
# 1. Load a "Map Maker" (The Model)
model = SentenceTransformer('all-MiniLM-L6-v2')
# 2. Our "Chunks" (Small slices of financial text)
chunks = [ "The company reported a 10% increase in total revenue.", "The quarterly earnings exceeded analyst expectations.", "The new office has a very large cafeteria for employees."]
# 3. Create the Embeddings (Turning text into math)
embeddings = model.encode(chunks)
# Let's look at the first chunk's "GPS Coordinate" (just the first 5 numbers)
print(f"Text: {chunks[0]}")
print(f"Embedding snippet: {embeddings[0]}")

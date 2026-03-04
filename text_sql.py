import sqlite3
from openai import OpenAI

# 1. SETUP: Database with Data
conn = sqlite3.connect("finance_v2.db")
cursor = conn.cursor()

# Create table
cursor.execute("""
CREATE TABLE IF NOT EXISTS Portfolios (
    client_id INT, 
    ticker TEXT, 
    shares INT, 
    cost_basis FLOAT
)""")

# ADD DATA: Let's put some numbers in the "vault"
sample_data = [
    (101, 'AAPL', 50, 150.00),
    (102, 'AAPL', 20, 155.50),
    (101, 'TSLA', 10, 240.00),
    (103, 'MSFT', 100, 310.00)
]
cursor.executemany("INSERT INTO Portfolios VALUES (?, ?, ?, ?)", sample_data)
conn.commit()

client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key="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",
)

# 2. SCHEMA EXTRACTION: Function to tell the AI what the DB looks like
def get_schema():
    cursor.execute("SELECT name, sql FROM sqlite_master WHERE type='table';")
    schema = cursor.fetchall()
    return "\n".join([f"Table: {name}\nDefinition: {sql}" for name, sql in schema])

# 3. THE CORE FUNCTION
def ask_database(user_question):
    schema = get_schema()
    
    # The "Vanilla" Prompt
    prompt = f"""
    You are a SQL expert. Given the database schema below, write a valid SQLite query to answer the user's question.
    Return ONLY the raw SQL code. No explanation.
    
    Database Schema:
    {schema}
    
    User Question: {user_question}
    SQL Query:
    """
    
    # Call the LLM
    response = client.chat.completions.create(
        model="arcee-ai/trinity-large-preview:free",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    
    sql_query = response.choices[0].message.content.strip()
    
    # Cleaning: Remove markdown formatting if the AI adds it
    sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
    
    print(f"--- Executing SQL: ---\n{sql_query}\n")

# 4. EXECUTION
    try:
        cursor.execute(sql_query)
        results = cursor.fetchall()
        return results
    except Exception as e:
        return f"Error executing SQL: {e}"

# 5. TEST IT
question = "How many total shares of AAPL do all clients own?"
answer = ask_database(question)
print(f"Result: {answer}")

conn.close()

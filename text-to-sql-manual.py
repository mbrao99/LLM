import sqlite3
from openai import OpenAI
import json

# --- 1. SETUP: DATABASE & MULTIPLE TABLES ---
conn = sqlite3.connect("investment_firm.db")
cursor = conn.cursor()

# Create multiple tables to simulate a real environment
cursor.execute("CREATE TABLE IF NOT EXISTS Clients (client_id INT, name TEXT, tier TEXT)")
cursor.execute("CREATE TABLE IF NOT EXISTS Trades (trade_id INT, client_id INT, ticker TEXT, amount FLOAT, date TEXT)")
cursor.execute("CREATE TABLE IF NOT EXISTS Security_Prices (ticker TEXT, price FLOAT, sector TEXT)")

# Insert Sample Data
cursor.executemany("INSERT INTO Clients VALUES (?,?,?)", [(101, 'Alice Smith', 'Gold'), (102, 'Bob Jones', 'Silver')])
cursor.executemany("INSERT INTO Trades VALUES (?,?,?,?,?)", [(1, 101, 'AAPL', 5000.0, '2024-01-10'), (2, 102, 'TSLA', 12000.0, '2024-01-11')])
cursor.executemany("INSERT INTO Security_Prices VALUES (?,?,?)", [('AAPL', 180.0, 'Tech'), ('TSLA', 240.0, 'Auto')])
conn.commit()

# --- 2. CONFIGURATION ---
client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key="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",
)

# This is our "Knowledge Base" of table descriptions
TABLE_INDEX = """
- Clients: Contains client_id, names, and membership tiers (Gold/Silver).
- Trades: Contains history of buy/sell orders, amounts, and dates.
- Security_Prices: Current market prices and sector classifications for stock tickers.
"""

# --- 3. AGENT TOOLS ---

def select_tables(user_question):
    """Step 1: The 'Router' - Picks relevant tables."""
    prompt = f"""
    Given the following table index, return a JSON list of table names needed to answer the question.
    Index: {TABLE_INDEX}
    Question: {user_question}
    Return format: {{"tables": ["table1", "table2"]}}
    """
    response = client.chat.completions.create(
        model="arcee-ai/trinity-large-preview:free",
        messages=[{"role": "user", "content": prompt}],
        response_format={ "type": "json_object" },
        temperature=0
    )
    return json.loads(response.choices[0].message.content)["tables"]

def get_specific_schemas(table_names):
    """Step 2: The 'Retriever' - Fetches the DDL for chosen tables."""
    schemas = []
    for name in table_names:
        cursor.execute(f"SELECT sql FROM sqlite_master WHERE type='table' AND name='{name}';")
        res = cursor.fetchone()
        if res: schemas.append(res[0])
    return "\n".join(schemas)

def generate_sql(user_question, schemas):
    """Step 3: The 'Generator' - Writes the SQL."""
    prompt = f"""
    You are a SQL expert. Use these schemas to answer the question:
    {schemas}
    
    Question: {user_question}
    Return ONLY the raw SQL query. No markdown.
    """
    response = client.chat.completions.create(
        model="arcee-ai/trinity-large-preview:free",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response.choices[0].message.content.strip()

# --- 4. THE MAIN AGENT LOOP ---

def finance_agent(question):
    print(f"🧐 Agent is thinking about: {question}")
    
    # 1. Routing
    needed_tables = select_tables(question)
    print(f"🎯 Step 1: Selected Tables -> {needed_tables}")
    
    # 2. Retrieval
    relevant_schema = get_specific_schemas(needed_tables)
    
    # 3. Generation
    sql = generate_sql(question, relevant_schema)
    # Clean SQL if model wraps it in backticks
    sql = sql.replace("```sql", "").replace("```", "").strip()
    print(f"💻 Step 2: Generated SQL -> {sql}")
    
    # 4. Execution
    try:
        cursor.execute(sql)
        results = cursor.fetchall()
        print(f"📊 Step 3: Execution Result -> {results}")
        return results
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

# --- 5. TEST IT ---
query = "What is the name of the client who made the largest trade?"
final_answer = finance_agent(query)

conn.close()
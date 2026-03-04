import sqlite3
import os
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit

# --- API CONFIGURATION ---
openai_api_key = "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"
base_url = "https://openrouter.ai/api/v1"
model = "arcee-ai/trinity-large-preview:free"

# --- STEP 1: DATABASE & DATA CREATION ---
def setup_database():
    db_file = "company_vault.db"
    # Remove existing db if you want a fresh start
    if os.path.exists(db_file):
        os.remove(db_file)
        
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()

    # 1. Create Tables
    cursor.execute("CREATE TABLE Clients (id INT, name TEXT, risk_profile TEXT)")
    cursor.execute("CREATE TABLE Investments (client_id INT, ticker TEXT, shares INT, purchase_price FLOAT)")
    cursor.execute("CREATE TABLE Market_Prices (ticker TEXT, current_price FLOAT)")

    # 2. Insert Sample Financial Data
    clients = [(1, 'Sarah Chen', 'Aggressive'), (2, 'Michael Ross', 'Conservative')]
    investments = [
        (1, 'NVDA', 100, 450.00), (1, 'BTC', 2, 45000.00),
        (2, 'AAPL', 50, 180.00), (2, 'AGG', 1000, 95.00)
    ]
    prices = [('NVDA', 720.00), ('BTC', 62000.00), ('AAPL', 190.00), ('AGG', 98.00)]

    cursor.executemany("INSERT INTO Clients VALUES (?,?,?)", clients)
    cursor.executemany("INSERT INTO Investments VALUES (?,?,?,?)", investments)
    cursor.executemany("INSERT INTO Market_Prices VALUES (?,?)", prices)
    
    conn.commit()
    conn.close()
    print("✅ Database 'company_vault.db' created with 3 tables and sample data.")

# --- STEP 2: THE AUTOMATED AGENT SETUP ---
def run_agent_query(user_input):
    # 1. Initialize the Database connection for LangChain
    db = SQLDatabase.from_uri("sqlite:///company_vault.db")

    # 2. Initialize the AI (OpenAI)
    # Ensure your OS environment variable 'OPENAI_API_KEY' is set
    # llm = ChatOpenAI(model="gpt-4o", temperature=0)
    llm = ChatOpenAI(
        model_name=model,
        api_key=openai_api_key,
        base_url=base_url,
        temperature=0
    )

    # 3. Setup the Toolkit (The "Hands" of the AI)
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)

    # 4. Create the SQL Agent
    # This agent uses the ReAct logic: it "thinks", then "acts" (runs SQL), then "observes" (results)
    agent_executor = create_sql_agent(
        llm=llm,
        toolkit=toolkit,
        verbose=True,  # Set to True to see the "Thinking" process!
        agent_type="openai-tools"
    )

    # 5. Run the query
    print(f"\n🚀 PROMPT: {user_input}")
    response = agent_executor.invoke({"input": user_input})
    return response["output"]

# --- EXECUTION ---
if __name__ == "__main__":
    # Set your key here if not in environment variables
    # os.environ["OPENAI_API_KEY"] = "sk-..."
    
    # 1. Build the DB
    setup_database()

    # 2. Ask a complex question involving JOINs and Calculations
    question = "Which client has the highest total portfolio value based on current market prices, and what is that value?"
    print(f"\n🎯 QUESTION: {question}")
    result = run_agent_query(question)
    
    print("\n" + "="*30)
    print("🤖 AI FINAL ANSWER:")
    print(result)
    print("="*30)
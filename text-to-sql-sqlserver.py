import os
from sqlalchemy import create_engine
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit

# --- CONFIGURATION: YOUR CONNECTION DETAILS ---
# Format: mssql+pyodbc://username:password@server_address/database_name?driver=ODBC+Driver+17+for+SQL+Server
SERVER = 'your_server_name'
DATABASE = 'FinanceDB'
USERNAME = 'your_user'
PASSWORD = 'your_password'
DRIVER = 'ODBC+Driver+17+for+SQL+Server' # Ensure this matches what's installed on your PC

connection_string = f"mssql+pyodbc://{USERNAME}:{PASSWORD}@{SERVER}/{DATABASE}?driver={DRIVER}"

# 1. Initialize the SQL Server connection
# 'echo=False' keeps the console clean; 'include_tables' limits what the AI sees
engine = create_engine(connection_string)
db = SQLDatabase(engine, sample_rows_in_table_info=3)

# 2. Setup the LLM
model = "arcee-ai/trinity-large-preview:free"
openai_api_key = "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"
base_url = "https://openrouter.ai/api/v1"

llm = ChatOpenAI(
        model_name=model,
        api_key=openai_api_key,
        base_url=base_url,
        temperature=0
    )

# 3. Setup the Toolkit (MSSQL Dialect aware)
toolkit = SQLDatabaseToolkit(db=db, llm=llm)

# 4. Create the Automated Agent
# It will automatically use T-SQL (MSSQL's language) instead of SQLite
agent_executor = create_sql_agent(
    llm=llm,
    toolkit=toolkit,
    verbose=True,
    agent_type="openai-tools"
)

# 5. EXECUTION WITH NLP SUMMARY
def ask_finance_bot(question):
    print(f"\n📈 Analyzing Enterprise Data for: {question}")
    
    # The agent runs the query and gets the raw data
    raw_response = agent_executor.invoke({"input": question})
    
    # Final step: Professional Financial Summary
    summary_prompt = f"""
    The following data was retrieved from the SQL Server regarding: {question}
    Data: {raw_response['output']}
    
    Please provide a concise, professional executive summary of this finding for a CFO.
    """
    
    summary_response = llm.invoke(summary_prompt)
    return summary_response.content

# --- TEST IT ---
if __name__ == "__main__":
    query = "Summarize the top 3 clients by total transaction volume in the last quarter."
    final_report = ask_finance_bot(query)
    
    print("\n" + "═"*50)
    print("🏢 EXECUTIVE SUMMARY")
    print("═"*50)
    print(final_report)
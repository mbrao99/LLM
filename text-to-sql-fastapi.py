import os
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit

# --- 1. CONFIGURATION & DATABASE SETUP ---
# Update these with your MSSQL credentials
DB_CONFIG = {
    "user": "your_user",
    "password": "your_password",
    "server": "your_server_name",
    "database": "FinanceDB",
    "driver": "ODBC+Driver+17+for+SQL+Server"
}

conn_str = f"mssql+pyodbc://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['server']}/{DB_CONFIG['database']}?driver={DB_CONFIG['driver']}"

# Initialize SQLAlchemy and LangChain DB
engine = create_engine(conn_str)
db = SQLDatabase(engine)

# Initialize LLM and Agent
llm = ChatOpenAI(model="gpt-4o", temperature=0)
toolkit = SQLDatabaseToolkit(db=db, llm=llm)
agent_executor = create_sql_agent(
    llm=llm,
    toolkit=toolkit,
    verbose=True,
    agent_type="openai-tools"
)

# --- 2. FASTAPI APP START ---
app = FastAPI(
    title="Enterprise Finance AI Agent",
    description="Text-to-SQL API for MSSQL Enterprise Data",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Define the request body structure
class QueryRequest(BaseModel):
    prompt: str
    model: Optional[str] = None  # Optional: allow clients to specify model if desired

# Define the response structure
class QueryResponse(BaseModel):
    question: str
    sql_query: str = "Hidden for security" # Optional: could return the actual SQL
    answer: str

@app.post("/ask", response_model=QueryResponse)
async def ask_finance_data(request: QueryRequest):
    """
    Takes a natural language question, converts to SQL, 
    executes on MSSQL, and returns a human-readable answer.
    """
    try:
        # Run the agent
        result = agent_executor.invoke({"input": request.prompt})
        
        return QueryResponse(
            question=request.prompt,
            answer=result["output"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {"message": "Finance AI Agent is Online. Visit /docs for Swagger UI."}

# To run locally: uvicorn main:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
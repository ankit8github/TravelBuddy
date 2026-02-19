from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import os

from Agent.Agentic_Workflow import GraphBuilder

load_dotenv()

app = FastAPI()

# CORS (restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------
# Request Schema
# -------------------------------

class QueryRequest(BaseModel):
    question: str


# -------------------------------
# Initialize Graph Once (Startup)
# -------------------------------

try:
    print("Initializing Graph at startup...")
    graph_builder = GraphBuilder(model_provider="groq")
    react_app = graph_builder()
    print("Graph initialized successfully ✅")

except Exception as e:
    print("Graph initialization failed ❌")
    print(str(e))
    react_app = None


# -------------------------------
# API Endpoint
# -------------------------------

@app.post("/query")
async def query_travel_agent(query: QueryRequest):
    try:
        if react_app is None:
            raise RuntimeError("Graph not initialized")

        print(f"Received Query: {query.question}")

        messages = {
            "messages": [
                {"role": "user", "content": query.question}
            ]
        }

        output = react_app.invoke(messages)

        # Extract final response
        if isinstance(output, dict) and "messages" in output:
            final_output = output["messages"][-1].content
        else:
            final_output = str(output)

        return {"answer": final_output}

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )
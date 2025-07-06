# main.py

from fastapi import FastAPI
from langserve import add_routes

from chain import rag_chain  # Ensure rag_chain is decorated with @chain

app = FastAPI(title="Agentic AI Deployment")

# Mount the RAG chain as a REST API route
add_routes(app, rag_chain, path="/rag")


@app.get("/")
async def root():
    return {
        "message": "Welcome to the Agentic AI Deployment API. Use the /rag endpoint for RAG queries."
    }

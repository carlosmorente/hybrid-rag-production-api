from fastapi import FastAPI
from pydantic import BaseModel, Field
from app.router import route_query

app = FastAPI(title="Hybrid RAG Production API", version="1.0.0")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    estimated_context_tokens: int = Field(default=1200, ge=0)
    top_k: int = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    query: str
    selected_model: str
    routing_tier: str
    routing_reason: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/query/plan", response_model=QueryResponse)
def plan_rag_execution(payload: QueryRequest):
    decision = route_query(payload.query, payload.estimated_context_tokens)
    return QueryResponse(
        query=payload.query,
        selected_model=decision.model,
        routing_tier=decision.tier,
        routing_reason=decision.reason,
    )

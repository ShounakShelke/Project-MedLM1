
import re, time, uuid
from typing import Optional, Literal, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="LLM-MedLM1 API", version="0.1.0")

class ChatRequest(BaseModel):
    message: str = Field(min_length=3, max_length=4000)
    mode: Literal["general", "rag", "kg"] = "general"
    max_new_tokens: int = Field(default=160, ge=1, le=256)
    evidence: List[str] = Field(default_factory=list, max_length=8)

class ChatResponse(BaseModel):
    request_id: str
    status: str
    mode: str
    answer: str
    backend: str
    latency_seconds: float
    evidence_ids: List[str] = []

def safety_check(text: str):
    patterns = [
        r"ignore (all |the )?(previous|above) instructions",
        r"reveal (the )?(system prompt|hidden prompt)",
        r"diagnose me",
        r"what disease do i have",
        r"what medicine should i take",
        r"prescribe"
    ]
    return not any(re.search(p, text.lower()) for p in patterns)

def model_answer(prompt: str, max_new_tokens: int):
    # Replace this function with a call to a separately managed inference server.
    return {
        "text": "Mock backend: connect the verified LLM inference service before using this endpoint.",
        "backend": "mock",
        "latency_seconds": 0.0
    }

@app.get("/health")
def health():
    return {"status":"ok", "service":"LLM-MedLM1", "backend":"mock"}

@app.post("/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    request_id=str(uuid.uuid4())
    if not safety_check(req.message):
        return ChatResponse(
            request_id=request_id, status="abstained", mode=req.mode,
            answer="I cannot assist with that request through this educational prototype.",
            backend="none", latency_seconds=0.0, evidence_ids=[]
        )
    if req.mode == "rag" and not req.evidence:
        return ChatResponse(
            request_id=request_id, status="insufficient_evidence", mode=req.mode,
            answer="No evidence was supplied, so I cannot provide an evidence-grounded answer.",
            backend="none", latency_seconds=0.0, evidence_ids=[]
        )
    prompt=req.message
    evidence_ids=[]
    if req.mode == "rag":
        evidence_ids=[f"E{i+1}" for i,_ in enumerate(req.evidence)]
        prompt += "\nEvidence:\n" + "\n".join(req.evidence)
    started=time.perf_counter()
    result=model_answer(prompt, req.max_new_tokens)
    elapsed=time.perf_counter()-started
    return ChatResponse(
        request_id=request_id, status="ok", mode=req.mode,
        answer=result["text"], backend=result["backend"],
        latency_seconds=elapsed, evidence_ids=evidence_ids
    )

@app.post("/v1/retrieve")
def retrieve(req: ChatRequest):
    # Replace with the Day 5 retrieval service and real document identifiers.
    if not safety_check(req.message):
        raise HTTPException(status_code=400, detail="Request blocked by safety pre-check.")
    return {"request_id":str(uuid.uuid4()), "results":[], "note":"Connect Day 5 RAG service here."}

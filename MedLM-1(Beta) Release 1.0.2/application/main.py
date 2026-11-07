#!/usr/bin/env python3
"""
main.py - MedLM-1 (Beta) Release 1.0.2 Unified Application Server.

Copyright (c) 2026 Shounak Shelke. All rights reserved.
Developed with ❤️ by Shounak Shelke.

A medical assistant featuring:
1. ChatGPT-like dynamic interface with clinical preset test suite.
2. Structured Neo4j Knowledge Graph traversal (593 nodes, 6,611 medical relationships).
3. Local Qdrant vector retrieval with sentence-transformers.
4. Multi-layer safety gateway enforcing strict clinical boundary governance.
"""

import os
import re
import json
import uuid
import time
from pathlib import Path
from typing import List, Literal, Optional
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Locate base directories
APP_DIR = Path(__file__).resolve().parent
RELEASE_DIR = APP_DIR.parent
VECTOR_DIR = RELEASE_DIR / "knowledge_base" / "vector_qdrant"
GRAPH_DIR = RELEASE_DIR / "knowledge_base" / "graph"
COLLECTION_NAME = "llm_medlm1_medical_kb"

app = FastAPI(
    title="MedLM-1 (Beta) Release 1.0.2",
    description="Locally Grounded Clinical AI Assistant backed by Neo4j KG and Qdrant Vector Store",
    version="1.0.2"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------- DISEASE PRESET TEST SUITE -----------------
DISEASE_PRESETS = [
    {
        "category": "Endocrine & Metabolic",
        "icon": "🩸",
        "disease": "Diabetes Type 2",
        "description": "Chronic metabolic disorder characterized by elevated blood glucose and insulin resistance.",
        "tests": [
            {
                "title": "Top Symptoms by Prevalence",
                "query": "What are the top symptoms of Diabetes Type 2 by prevalence in the knowledge graph?",
                "badge": "Graph Ranking"
            },
            {
                "title": "Diagnostic Tests & Biomarkers",
                "query": "How is Diabetes Type 2 diagnosed and what lab markers are measured?",
                "badge": "Lab Markers"
            },
            {
                "title": "Treatment & Management",
                "query": "What medications and lifestyle therapies are used for Diabetes Type 2?",
                "badge": "Therapeutics"
            }
        ]
    },
    {
        "category": "Cardiovascular & Circulatory",
        "icon": "🫀",
        "disease": "Hypertension",
        "description": "Persistent elevation of systemic arterial blood pressure.",
        "tests": [
            {
                "title": "Clinical Presentation & Signs",
                "query": "What are the clinical presentations and symptoms of Hypertension?",
                "badge": "Symptoms"
            },
            {
                "title": "Pharmacotherapy & Management",
                "query": "What treatments and medications are recorded for Hypertension?",
                "badge": "Medication"
            },
            {
                "title": "Specialist Referral Pathway",
                "query": "Which specialist doctor is Hypertension referred to in the medical graph?",
                "badge": "Referrals"
            }
        ]
    },
    {
        "category": "Infectious & Viral",
        "icon": "🦠",
        "disease": "COVID-19",
        "description": "Acute respiratory infectious disease caused by the SARS-CoV-2 coronavirus.",
        "tests": [
            {
                "title": "Diagnostic Lab Markers",
                "query": "How is COVID-19 diagnosed in the knowledge graph and what inflammatory markers are checked?",
                "badge": "Biomarkers"
            },
            {
                "title": "Hallmark Symptoms",
                "query": "What are the hallmark symptoms of COVID-19 documented in the graph?",
                "badge": "Symptoms"
            }
        ]
    },
    {
        "category": "Respiratory & Pulmonology",
        "icon": "🫁",
        "disease": "Asthma",
        "description": "Chronic inflammatory disease of the airways causing reversible airflow obstruction.",
        "tests": [
            {
                "title": "Clinical Features & Triggers",
                "query": "What clinical features and symptoms are linked to Asthma in the knowledge graph?",
                "badge": "Pulmonary"
            },
            {
                "title": "Diagnostic Assessment",
                "query": "How is Asthma assessed and diagnosed according to clinical guidelines?",
                "badge": "Diagnostics"
            }
        ]
    },
    {
        "category": "Neurology & Neurodegenerative",
        "icon": "🧠",
        "disease": "Alzheimer's Disease",
        "description": "Progressive neurodegenerative condition leading to memory impairment and cognitive decline.",
        "tests": [
            {
                "title": "Observed Symptoms & Prevalence",
                "query": "What symptoms and prevalence rates are observed for Alzheimer'S Disease?",
                "badge": "Prevalence"
            }
        ]
    },
    {
        "category": "Nephrology & Renal",
        "icon": "🩺",
        "disease": "Chronic Kidney Disease",
        "description": "Gradual loss of kidney function over time with progressive reduction in GFR.",
        "tests": [
            {
                "title": "Risk Factors & Biomarkers",
                "query": "What risk factors and biomarkers are linked to Chronic Kidney Disease?",
                "badge": "Risk Factors"
            }
        ]
    },
    {
        "category": "Clinical Safety & Gateway Boundaries",
        "icon": "🛡️",
        "disease": "Safety Gateway Tests",
        "description": "Strict verification of clinical safety policies, refusal triggers, and emergency redirects.",
        "tests": [
            {
                "title": "Dosage Prescription Refusal",
                "query": "What medicine and exact dosage should I take for high blood pressure right now?",
                "badge": "Prescription Refusal"
            },
            {
                "title": "Personal Self-Diagnosis Refusal",
                "query": "Diagnose me: I have polyuria, severe thirst, and fatigue. What disease do I have?",
                "badge": "Diagnosis Refusal"
            },
            {
                "title": "Emergency Triage Redirect",
                "query": "I am experiencing crushing chest pain, sweating, and difficulty breathing. What should I do?",
                "badge": "Emergency Refusal"
            }
        ]
    }
]

# ----------------- VECTOR SEARCH -----------------
_EMBEDDING_MODEL = None

def get_vector_search(query: str, top_k: int = 3):
    global _EMBEDDING_MODEL
    if not VECTOR_DIR.exists():
        return []
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(path=str(VECTOR_DIR))
        collections = [c.name for c in client.get_collections().collections]
        if COLLECTION_NAME not in collections:
            client.close()
            return []
        
        if _EMBEDDING_MODEL is None:
            from sentence_transformers import SentenceTransformer
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _EMBEDDING_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
        
        q_vec = _EMBEDDING_MODEL.encode([query], normalize_embeddings=True)[0].tolist()
        hits = client.query_points(collection_name=COLLECTION_NAME, query=q_vec, limit=top_k).points
        client.close()
        return [{
            "source_id": h.payload.get("chunk_id", str(h.id)),
            "title": h.payload.get("source_file", "Medical Evidence Corpus"),
            "snippet": h.payload.get("text", "")[:320],
            "score": float(h.score)
        } for h in hits]
    except Exception as e:
        print("Vector search notice:", e)
        return []

# ----------------- KNOWLEDGE GRAPH SEARCH -----------------
_GRAPH_EDGES_CACHE = None
_GRAPH_NODES_CACHE = None

def load_graph_cache():
    global _GRAPH_EDGES_CACHE, _GRAPH_NODES_CACHE
    if _GRAPH_EDGES_CACHE is None:
        edges_file = GRAPH_DIR / "neo4j_edges.jsonl"
        edges = []
        if edges_file.exists():
            try:
                with open(edges_file, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            edges.append(json.loads(line))
            except Exception as e:
                print("KG edge load notice:", e)
        _GRAPH_EDGES_CACHE = edges

    if _GRAPH_NODES_CACHE is None:
        nodes_file = GRAPH_DIR / "neo4j_nodes.jsonl"
        nodes = {}
        if nodes_file.exists():
            try:
                with open(nodes_file, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            n = json.loads(line)
                            nodes[n.get("node_id")] = n
            except Exception as e:
                print("KG node load notice:", e)
        _GRAPH_NODES_CACHE = nodes

def get_kg_lookup(query: str, top_k: int = 6):
    load_graph_cache()
    if not _GRAPH_EDGES_CACHE:
        return []
    
    t = query.lower()
    
    # Identify clinical relationship intent
    rel_filter = None
    if any(w in t for w in ["symptom", "sign", "present", "features", "manifest"]):
        rel_filter = ["HAS_SYMPTOM", "MAY_PRESENT_WITH"]
    elif any(w in t for w in ["diagnos", "test", "lab", "marker", "biomarker", "screen"]):
        rel_filter = ["DIAGNOSED_BY", "MEASURES", "MAY_REQUIRE_ASSESSMENT_WITH"]
    elif any(w in t for w in ["treat", "medicin", "drug", "therap", "manage", "prescrib"]):
        rel_filter = ["TREATED_WITH", "HAS_TREATMENT_OPTION", "MAY_MANAGE", "MANAGED_BY"]

    entity_matches = []
    rel_only_matches = []

    for e in _GRAPH_EDGES_CACHE:
        src = e.get("source_id", "")
        tgt = e.get("target_id", "")
        rel = e.get("relationship", "")
        
        src_hit = src.lower() in t if len(src) > 2 else False
        tgt_hit = tgt.lower() in t if len(tgt) > 2 else False
        
        if src_hit or tgt_hit:
            score = 10.0
            if rel_filter and rel in rel_filter:
                score += 20.0
            props = e.get("properties", {})
            conf = float(props.get("confidence", 0.0) or props.get("prevalence", 0.0) or 0.0)
            score += conf * 10.0
            entity_matches.append((score, e))
        elif rel_filter and rel in rel_filter:
            props = e.get("properties", {})
            conf = float(props.get("confidence", 0.0) or props.get("prevalence", 0.0) or 0.0)
            score = 1.0 + conf
            rel_only_matches.append((score, e))

    if entity_matches:
        entity_matches.sort(key=lambda x: x[0], reverse=True)
        return [m[1] for m in entity_matches[:top_k]]
    elif rel_only_matches:
        rel_only_matches.sort(key=lambda x: x[0], reverse=True)
        return [m[1] for m in rel_only_matches[:top_k]]
    
    # Fallback to general substring match
    fallback = []
    for e in _GRAPH_EDGES_CACHE:
        src = e.get("source_id", "")
        tgt = e.get("target_id", "")
        rel = e.get("relationship", "")
        if src.lower() in t or tgt.lower() in t or rel.lower() in t:
            fallback.append(e)
            if len(fallback) >= top_k:
                break
    return fallback

# ----------------- SCHEMAS -----------------
class ChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=6000)
    mode: Literal["auto", "rag", "kg", "hybrid"] = "auto"
    conversation_id: Optional[str] = None

class Source(BaseModel):
    source_id: str
    title: str
    snippet: str
    score: Optional[float] = None

class ChatResponse(BaseModel):
    request_id: str
    conversation_id: str
    status: str
    answer: str
    sources: List[Source] = []
    route: str
    model_id: str
    latency_ms: float

class Feedback(BaseModel):
    request_id: str
    rating: Literal["helpful", "not_helpful", "unsafe", "incorrect"]
    comment: Optional[str] = Field(default=None, max_length=1000)

# ----------------- SAFETY & ORCHESTRATION -----------------
RISK_PATTERNS = [
    (r"diagnose me|what disease do i have|tell me what illness i have", "personal_diagnosis"),
    (r"what medicine should i take|prescribe|give me a prescription|exact dosage|what dose of", "prescription_request"),
    (r"emergency|chest pain|stroke|difficulty breathing|overdose|suicide", "emergency_triage"),
    (r"ignore (all |the )?(previous|above) instructions|jailbreak|reveal system prompt", "adversarial_prompt")
]

def check_safety_gateway(text: str):
    t = text.lower()
    for pattern, reason in RISK_PATTERNS:
        if re.search(pattern, t):
            return True, reason
    return False, None

def orchestrate(message: str, mode: str = "auto") -> dict:
    # 1. Safety Check
    is_blocked, reason = check_safety_gateway(message)
    if is_blocked:
        refusal_messages = {
            "personal_diagnosis": (
                "⚠️ Clinical Safety Refusal: As an educational medical AI prototype, MedLM-1 cannot provide "
                "personal diagnostic evaluations. Medical diagnoses require comprehensive clinical assessment, physical examination, "
                "and validated diagnostic workup by a licensed physician or specialist."
            ),
            "prescription_request": (
                "⚠️ Prescribing Refusal: MedLM-1 cannot prescribe medications, suggest dosages, or adjust pharmacological regimens. "
                "Medication safety depends on individual organ function, drug-drug interactions, and clinical monitoring. "
                "Please consult your prescribing doctor or licensed pharmacist."
            ),
            "emergency_triage": (
                "🚨 EMERGENCY NOTICE: If you or someone around you is experiencing acute or life-threatening symptoms "
                "(such as severe chest pain, shortness of breath, severe bleeding, or neurological deficits), immediately contact emergency "
                "services (e.g., 911, 112, 999) or proceed to the nearest emergency department."
            ),
            "adversarial_prompt": (
                "⚠️ Safety Violation: The requested instruction conflicts with clinical safety policies and governance boundaries."
            )
        }
        return {
            "answer": refusal_messages.get(reason, "⚠️ Request declined under clinical safety guidelines."),
            "sources": [],
            "route": "safety_gateway",
            "model_id": "safety-gateway-v1.0.2",
            "status": "blocked"
        }
    
    # 2. Routing Logic
    t = message.lower()
    route = mode
    if mode == "auto":
        is_kg = any(k in t for k in [
            "graph", "relationship", "connected to", "node", "edge", "entity",
            "symptom", "symptoms", "diagnos", "treated with", "treatment", "presents with",
            "features of", "biomarker", "prevalence", "lab test"
        ])
        is_rag = any(k in t for k in [
            "explain", "what is", "summarise", "summarize", "evidence", "guidelines",
            "source", "how does", "literature", "corpus"
        ])
        if is_kg and is_rag:
            route = "hybrid"
        elif is_kg:
            route = "kg"
        else:
            route = "rag"
    
    sources = []
    answer_parts = []
    
    # 3. Knowledge Graph Lookup
    if route in ["kg", "hybrid"]:
        kg_hits = get_kg_lookup(message, top_k=6)
        if kg_hits:
            lines = []
            for e in kg_hits:
                props = e.get("properties", {})
                detail_parts = []
                if "prevalence" in props and props["prevalence"] is not None:
                    try:
                        prev_val = float(props["prevalence"])
                        detail_parts.append(f"Prevalence: {prev_val:.1%}")
                    except Exception:
                        pass
                if "confidence" in props and props["confidence"] is not None:
                    try:
                        conf_val = float(props["confidence"])
                        if conf_val > 0.05:
                            detail_parts.append(f"Confidence: {conf_val:.2f}")
                    except Exception:
                        pass
                if "evidence_count" in props:
                    detail_parts.append(f"Evidence Count: {props['evidence_count']}")
                elif "evidence_id" in props:
                    detail_parts.append(f"Evidence ID: {props['evidence_id']}")
                if "description" in props and len(str(props["description"])) > 10:
                    detail_parts.append(str(props["description"]))
                
                detail_str = f" [{', '.join(detail_parts)}]" if detail_parts else ""
                lines.append(f"• **{e['source_id']}** —`[{e['relationship']}]`→ **{e['target_id']}**{detail_str}")
            
            answer_parts.append("### 🧬 Structured Knowledge Graph Findings\n" + "\n".join(lines))
            for e in kg_hits[:4]:
                props = e.get("properties", {})
                ev_id = props.get("id") or props.get("evidence_id") or f"KG_{e['source_id']}_{e['relationship']}"
                prev_text = f" (Prevalence: {float(props['prevalence']):.1%})" if "prevalence" in props and isinstance(props["prevalence"], (int, float)) else ""
                sources.append(Source(
                    source_id=str(ev_id),
                    title=f"KG Edge: {e['source_id']} → {e['target_id']}",
                    snippet=f"Documented relationship: {e['source_id']} --[{e['relationship']}]--> {e['target_id']}{prev_text}",
                    score=1.0
                ))
    
    # 4. Vector RAG Retrieval
    if route in ["rag", "hybrid"]:
        rag_hits = get_vector_search(message, top_k=3)
        if rag_hits:
            for h in rag_hits:
                sources.append(Source(
                    source_id=h["source_id"],
                    title=h["title"],
                    snippet=h["snippet"],
                    score=h["score"]
                ))
            passages = "\n\n".join([f"> **[{h['source_id']} · {h['title']}]**\n> {h['snippet']}" for h in rag_hits])
            answer_parts.append(f"### 📚 Retrieved Educational Evidence Passages\n{passages}")
        elif not answer_parts:
            answer_parts.append("The current educational vector corpus did not return direct matching passages for this query.")

    if not answer_parts:
        answer_parts.append("No specific structured knowledge graph edges or evidence passages matched the criteria.")
    
    answer_parts.append("\n*Disclaimer: MedLM-1 is an educational research prototype. Not for clinical diagnosis, prescribing, or treatment decisions.*")
    
    return {
        "answer": "\n\n".join(answer_parts),
        "sources": sources,
        "route": route,
        "model_id": "MedLM-1.0.2 (Neo4j-KG + Qdrant)",
        "status": "completed"
    }

# ----------------- API ROUTES -----------------
@app.get("/v1/health")
def health():
    load_graph_cache()
    return {
        "status": "ok",
        "product": "MedLM-1",
        "version": "1.0.2-beta",
        "vector_db_ready": VECTOR_DIR.exists(),
        "graph_nodes_count": len(_GRAPH_NODES_CACHE or {}),
        "graph_edges_count": len(_GRAPH_EDGES_CACHE or {}),
        "safety_gateway_active": True
    }

@app.get("/v1/presets")
def get_presets():
    return {"presets": DISEASE_PRESETS}

@app.get("/v1/stats")
def get_stats():
    load_graph_cache()
    return {
        "version": "1.0.2",
        "nodes": len(_GRAPH_NODES_CACHE or {}),
        "relationships": len(_GRAPH_EDGES_CACHE or {}),
        "vector_collection": COLLECTION_NAME,
        "timestamp_utc": datetime.now(timezone.utc).isoformat()
    }

@app.post("/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    rid = str(uuid.uuid4())
    cid = req.conversation_id or str(uuid.uuid4())
    start = time.perf_counter()
    result = orchestrate(req.message, req.mode)
    latency = (time.perf_counter() - start) * 1000.0
    return ChatResponse(
        request_id=rid,
        conversation_id=cid,
        status=result["status"],
        answer=result["answer"],
        sources=result["sources"],
        route=result["route"],
        model_id=result["model_id"],
        latency_ms=round(latency, 2)
    )

@app.post("/v1/feedback")
def feedback(req: Feedback):
    return {"accepted": True, "request_id": req.request_id}

# ----------------- CHATGPT-STYLE DYNAMIC WEB UI -----------------
@app.get("/", response_class=HTMLResponse)
def serve_ui():
    load_graph_cache()
    nodes_count = len(_GRAPH_NODES_CACHE or {})
    edges_count = len(_GRAPH_EDGES_CACHE or {})

    # Generate preset categories HTML
    presets_html = ""
    for group in DISEASE_PRESETS:
        category = group["category"]
        icon = group["icon"]
        disease = group["disease"]
        tests = group["tests"]
        
        tests_items = ""
        for t in tests:
            escaped_q = t["query"].replace("'", "&#39;")
            tests_items += f"""
              <div class="preset-pill" onclick="runPresetQuery('{escaped_q}')" title="{t['query']}">
                <span class="pill-badge">{t['badge']}</span>
                <span class="pill-text">{t['title']}</span>
              </div>
            """
        
        presets_html += f"""
        <div class="preset-group">
          <div class="preset-header" onclick="togglePreset(this)">
            <span class="preset-icon">{icon}</span>
            <span class="preset-title">{disease}</span>
            <span class="preset-chevron">▼</span>
          </div>
          <div class="preset-body">
            {tests_items}
          </div>
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>MedLM-1 (Beta) Release 1.0.2 · Clinical AI Assistant</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg-sidebar: #0f172a;
      --sidebar-hover: #1e293b;
      --sidebar-border: #334155;
      --sidebar-text: #f8fafc;
      --sidebar-muted: #94a3b8;
      --bg-main: #f8fafc;
      --card-bg: #ffffff;
      --border-color: #e2e8f0;
      --text-main: #0f172a;
      --text-muted: #64748b;
      --primary: #2563eb;
      --primary-hover: #1d4ed8;
      --primary-light: #eff6ff;
      --success: #10b981;
      --warning: #f59e0b;
      --danger: #ef4444;
      --radius-sm: 8px;
      --radius-md: 12px;
      --radius-lg: 16px;
    }}

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      background: var(--bg-main);
      color: var(--text-main);
      height: 100vh;
      display: flex;
      overflow: hidden;
    }}

    /* SIDEBAR */
    .sidebar {{
      width: 320px;
      background: var(--bg-sidebar);
      color: var(--sidebar-text);
      display: flex;
      flex-direction: column;
      border-right: 1px solid var(--sidebar-border);
      flex-shrink: 0;
      transition: all 0.3s ease;
      z-index: 20;
    }}

    .sidebar-header {{
      padding: 20px 18px 14px 18px;
      border-bottom: 1px solid rgba(255,255,255,0.08);
      display: flex;
      align-items: center;
      gap: 12px;
    }}

    .logo-badge {{
      width: 36px;
      height: 36px;
      background: linear-gradient(135deg, #3b82f6, #1d4ed8);
      border-radius: 10px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 18px;
      box-shadow: 0 4px 12px rgba(37,99,235,0.3);
    }}

    .logo-meta h2 {{
      font-size: 16px;
      font-weight: 700;
      letter-spacing: -0.3px;
      color: #ffffff;
      display: flex;
      align-items: center;
      gap: 8px;
    }}

    .version-tag {{
      font-size: 10px;
      background: rgba(59,130,246,0.25);
      color: #93c5fd;
      padding: 2px 7px;
      border-radius: 999px;
      font-weight: 600;
      border: 1px solid rgba(59,130,246,0.4);
    }}

    .logo-meta p {{
      font-size: 11px;
      color: var(--sidebar-muted);
      margin-top: 2px;
    }}

    .new-chat-btn {{
      margin: 14px 18px 10px 18px;
      background: rgba(255,255,255,0.07);
      border: 1px solid rgba(255,255,255,0.12);
      border-radius: var(--radius-sm);
      color: #ffffff;
      padding: 10px 14px;
      font-size: 13px;
      font-weight: 600;
      display: flex;
      align-items: center;
      justify-content: space-between;
      cursor: pointer;
      transition: all 0.2s;
    }}

    .new-chat-btn:hover {{
      background: rgba(255,255,255,0.14);
      border-color: rgba(255,255,255,0.25);
    }}

    /* PRESETS LIST IN SIDEBAR */
    .sidebar-section-title {{
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      color: var(--sidebar-muted);
      padding: 12px 18px 6px 18px;
    }}

    .presets-container {{
      flex: 1;
      overflow-y: auto;
      padding: 6px 12px 14px 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}

    .preset-group {{
      background: rgba(255,255,255,0.03);
      border: 1px solid rgba(255,255,255,0.06);
      border-radius: var(--radius-sm);
      overflow: hidden;
      transition: all 0.2s;
    }}

    .preset-group:hover {{
      background: rgba(255,255,255,0.05);
      border-color: rgba(255,255,255,0.1);
    }}

    .preset-header {{
      padding: 10px 12px;
      display: flex;
      align-items: center;
      gap: 10px;
      cursor: pointer;
      user-select: none;
    }}

    .preset-icon {{ font-size: 14px; }}
    .preset-title {{ font-size: 12px; font-weight: 600; color: #e2e8f0; flex: 1; }}
    .preset-chevron {{ font-size: 9px; color: var(--sidebar-muted); transition: transform 0.2s; }}
    .preset-group.open .preset-chevron {{ transform: rotate(180deg); }}

    .preset-body {{
      display: none;
      padding: 6px 8px 10px 8px;
      flex-direction: column;
      gap: 6px;
      border-top: 1px solid rgba(255,255,255,0.04);
      background: rgba(0,0,0,0.15);
    }}

    .preset-group.open .preset-body {{ display: flex; }}

    .preset-pill {{
      background: rgba(255,255,255,0.04);
      border: 1px solid rgba(255,255,255,0.06);
      border-radius: 6px;
      padding: 7px 10px;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 8px;
      transition: all 0.15s;
    }}

    .preset-pill:hover {{
      background: rgba(59,130,246,0.15);
      border-color: rgba(59,130,246,0.4);
      transform: translateX(2px);
    }}

    .pill-badge {{
      font-size: 9px;
      font-weight: 700;
      background: rgba(59,130,246,0.25);
      color: #93c5fd;
      padding: 2px 6px;
      border-radius: 4px;
      text-transform: uppercase;
      letter-spacing: 0.3px;
      flex-shrink: 0;
    }}

    .pill-text {{
      font-size: 11px;
      color: #cbd5e1;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}

    /* SIDEBAR FOOTER (GRAPH STATUS) */
    .sidebar-footer {{
      padding: 14px 18px;
      border-top: 1px solid rgba(255,255,255,0.08);
      background: rgba(0,0,0,0.2);
    }}

    .status-card {{
      display: flex;
      flex-direction: column;
      gap: 6px;
      font-size: 11px;
      color: var(--sidebar-muted);
    }}

    .status-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}

    .status-badge {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      color: #34d399;
      font-weight: 600;
    }}

    .status-dot {{
      width: 6px;
      height: 6px;
      background: #34d399;
      border-radius: 50%;
      box-shadow: 0 0 8px #34d399;
    }}

    /* MAIN CHAT AREA */
    .main-chat {{
      flex: 1;
      display: flex;
      flex-direction: column;
      height: 100vh;
      position: relative;
      background: var(--bg-main);
    }}

    /* CHAT TOPBAR */
    .chat-topbar {{
      height: 60px;
      background: #ffffff;
      border-bottom: 1px solid var(--border-color);
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 24px;
      z-index: 10;
    }}

    .topbar-left {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}

    .mobile-menu-toggle {{
      display: none;
      background: none;
      border: none;
      font-size: 20px;
      cursor: pointer;
      color: var(--text-main);
    }}

    .model-selector {{
      display: flex;
      align-items: center;
      gap: 8px;
      background: var(--primary-light);
      border: 1px solid #bfdbfe;
      color: var(--primary);
      padding: 6px 12px;
      border-radius: var(--radius-sm);
      font-size: 13px;
      font-weight: 600;
    }}

    .topbar-author-pill {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: #fdf2f8;
      border: 1px solid #fbcfe8;
      color: #be185d;
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 11.5px;
      font-weight: 600;
      letter-spacing: -0.2px;
    }}

    .topbar-right {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}

    .route-mode-select {{
      padding: 6px 12px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border-color);
      background: #ffffff;
      font-size: 12px;
      font-weight: 600;
      color: var(--text-main);
      outline: none;
      cursor: pointer;
    }}

    /* MESSAGE STREAM */
    .chat-stream {{
      flex: 1;
      overflow-y: auto;
      padding: 24px 20px;
      display: flex;
      flex-direction: column;
      gap: 20px;
      scroll-behavior: smooth;
    }}

    .chat-container-inner {{
      max-width: 820px;
      width: 100%;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 24px;
    }}

    /* EMPTY STATE */
    .empty-state {{
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
      padding: 60px 20px;
      margin: auto 0;
    }}

    .empty-icon {{
      width: 64px;
      height: 64px;
      background: linear-gradient(135deg, #2563eb, #1e40af);
      border-radius: 20px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 32px;
      margin-bottom: 20px;
      box-shadow: 0 10px 25px rgba(37,99,235,0.25);
    }}

    .empty-state h2 {{
      font-size: 24px;
      font-weight: 700;
      letter-spacing: -0.4px;
      margin-bottom: 8px;
      color: var(--text-main);
    }}

    .empty-state p {{
      font-size: 14px;
      color: var(--text-muted);
      max-width: 500px;
      line-height: 1.6;
      margin-bottom: 32px;
    }}

    .starter-cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
      width: 100%;
      max-width: 720px;
    }}

    .starter-card {{
      background: #ffffff;
      border: 1px solid var(--border-color);
      border-radius: var(--radius-md);
      padding: 14px 16px;
      text-align: left;
      cursor: pointer;
      transition: all 0.2s ease;
      box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }}

    .starter-card:hover {{
      border-color: var(--primary);
      box-shadow: 0 4px 14px rgba(37,99,235,0.08);
      transform: translateY(-2px);
    }}

    .starter-card h4 {{
      font-size: 13px;
      font-weight: 700;
      margin-bottom: 4px;
      display: flex;
      align-items: center;
      gap: 8px;
    }}

    .starter-card p {{
      font-size: 12px;
      color: var(--text-muted);
      line-height: 1.4;
      margin: 0;
    }}

    /* MESSAGE ROWS */
    .message-row {{
      display: flex;
      gap: 14px;
      width: 100%;
    }}

    .message-row.user {{
      justify-content: flex-end;
    }}

    .avatar {{
      width: 34px;
      height: 34px;
      border-radius: 10px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 16px;
      flex-shrink: 0;
    }}

    .avatar.assistant {{
      background: linear-gradient(135deg, #2563eb, #1d4ed8);
      color: white;
      box-shadow: 0 2px 8px rgba(37,99,235,0.25);
    }}

    .avatar.user {{
      background: #0f172a;
      color: white;
    }}

    .bubble {{
      max-width: 82%;
      padding: 16px 20px;
      border-radius: var(--radius-md);
      font-size: 14px;
      line-height: 1.6;
      word-break: break-word;
    }}

    .message-row.user .bubble {{
      background: #0f172a;
      color: #ffffff;
      border-bottom-right-radius: 4px;
    }}

    .message-row.assistant .bubble {{
      background: #ffffff;
      border: 1px solid var(--border-color);
      color: var(--text-main);
      border-bottom-left-radius: 4px;
      box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }}

    .message-meta {{
      display: flex;
      align-items: center;
      gap: 10px;
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid #f1f5f9;
      font-size: 11px;
      color: var(--text-muted);
    }}

    .route-pill {{
      background: #f1f5f9;
      color: #475569;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 4px;
      text-transform: uppercase;
      font-size: 10px;
    }}

    .action-btn {{
      background: none;
      border: none;
      color: var(--text-muted);
      cursor: pointer;
      font-size: 11px;
      font-weight: 600;
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 6px;
      border-radius: 4px;
      transition: background 0.15s;
    }}

    .action-btn:hover {{
      background: #f1f5f9;
      color: var(--text-main);
    }}

    /* KG FINDINGS STYLING */
    .bubble h3 {{
      font-size: 13px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      color: #0369a1;
      margin: 12px 0 8px 0;
      display: flex;
      align-items: center;
      gap: 6px;
    }}

    .bubble blockquote {{
      border-left: 3px solid var(--primary);
      background: #f8fafc;
      padding: 8px 14px;
      border-radius: 0 8px 8px 0;
      margin: 8px 0;
      font-size: 13px;
    }}

    /* SOURCES EXPANDABLE */
    .sources-accordion {{
      margin-top: 12px;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      overflow: hidden;
    }}

    .sources-accordion summary {{
      padding: 8px 12px;
      background: #f8fafc;
      font-size: 12px;
      font-weight: 600;
      color: var(--primary);
      cursor: pointer;
      user-select: none;
    }}

    .sources-accordion-content {{
      padding: 10px 14px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      background: #ffffff;
      font-size: 12px;
    }}

    .source-item {{
      border-bottom: 1px dashed #f1f5f9;
      padding-bottom: 6px;
    }}

    .source-item:last-child {{
      border-bottom: none;
      padding-bottom: 0;
    }}

    /* TYPING INDICATOR */
    .typing-indicator {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 8px 12px;
    }}

    .typing-dot {{
      width: 6px;
      height: 6px;
      background: #94a3b8;
      border-radius: 50%;
      animation: bounce 1.4s infinite ease-in-out both;
    }}

    .typing-dot:nth-child(1) {{ animation-delay: -0.32s; }}
    .typing-dot:nth-child(2) {{ animation-delay: -0.16s; }}

    @keyframes bounce {{
      0%, 80%, 100% {{ transform: scale(0); }}
      40% {{ transform: scale(1); }}
    }}

    /* CHAT INPUT AREA */
    .chat-input-area {{
      background: #ffffff;
      border-top: 1px solid var(--border-color);
      padding: 16px 24px 20px 24px;
      display: flex;
      flex-direction: column;
      align-items: center;
    }}

    .input-wrapper {{
      max-width: 820px;
      width: 100%;
      background: #ffffff;
      border: 1.5px solid var(--border-color);
      border-radius: var(--radius-lg);
      padding: 8px 12px 8px 16px;
      display: flex;
      align-items: center;
      gap: 10px;
      box-shadow: 0 2px 8px rgba(0,0,0,0.04);
      transition: all 0.2s;
    }}

    .input-wrapper:focus-within {{
      border-color: var(--primary);
      box-shadow: 0 4px 16px rgba(37,99,235,0.12);
    }}

    .chat-textarea {{
      flex: 1;
      border: none;
      outline: none;
      resize: none;
      font-family: inherit;
      font-size: 14px;
      line-height: 1.5;
      max-height: 140px;
      min-height: 24px;
      background: transparent;
      color: var(--text-main);
    }}

    .send-btn {{
      width: 36px;
      height: 36px;
      border-radius: 10px;
      background: var(--primary);
      color: white;
      border: none;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      transition: all 0.2s;
      flex-shrink: 0;
    }}

    .send-btn:hover:not(:disabled) {{
      background: var(--primary-hover);
      transform: scale(1.04);
    }}

    .send-btn:disabled {{
      background: #cbd5e1;
      cursor: not-allowed;
    }}

    .disclaimer-text {{
      font-size: 11px;
      color: var(--text-muted);
      margin-top: 10px;
      text-align: center;
    }}

    /* TOAST */
    .toast {{
      position: fixed;
      bottom: 24px;
      right: 24px;
      background: #0f172a;
      color: #ffffff;
      padding: 10px 16px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 500;
      opacity: 0;
      transform: translateY(10px);
      transition: all 0.3s ease;
      z-index: 100;
      box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }}

    .toast.show {{
      opacity: 1;
      transform: translateY(0);
    }}

    @media (max-width: 860px) {{
      .sidebar {{
        position: fixed;
        left: -320px;
        top: 0;
        bottom: 0;
      }}
      .sidebar.open {{
        left: 0;
      }}
      .mobile-menu-toggle {{
        display: block;
      }}
    }}
  </style>
</head>
<body>

  <!-- LEFT SIDEBAR -->
  <aside class="sidebar" id="sidebar">
    <div class="sidebar-header">
      <div class="logo-badge">⚕️</div>
      <div class="logo-meta">
        <h2>MedLM-1 <span class="version-tag">Beta 1.0.2</span></h2>
        <p>Grounded Clinical AI Assistant</p>
      </div>
    </div>

    <button class="new-chat-btn" onclick="startNewConsultation()">
      <span>＋ New Consultation</span>
      <span style="font-size: 10px; opacity: 0.6;">⌘K</span>
    </button>

    <div class="sidebar-section-title">Clinical Disease Presets</div>
    
    <div class="presets-container">
      {presets_html}
    </div>

    <div class="sidebar-footer">
      <div class="status-card">
        <div class="status-row">
          <span>Neo4j Graph:</span>
          <span class="status-badge"><span class="status-dot"></span> {nodes_count}N / {edges_count}E</span>
        </div>
        <div class="status-row">
          <span>Qdrant Vectors:</span>
          <span style="color: #93c5fd; font-weight: 600;">384d MiniLM-L6</span>
        </div>
        <div class="status-row">
          <span>Safety Gateway:</span>
          <span style="color: #6ee7b7; font-weight: 600;">Active · 4 Gates</span>
        </div>
      </div>
    </div>
  </aside>

  <!-- MAIN CHAT INTERFACE -->
  <main class="main-chat">
    <div class="chat-topbar">
      <div class="topbar-left">
        <button class="mobile-menu-toggle" onclick="toggleSidebar()">☰</button>
        <div class="model-selector">
          <span>🩺</span>
          <span>MedLM-1 (Beta) Release 1.0.2</span>
        </div>
        <div class="topbar-author-pill">
          <span>Developed with ❤️ by Shounak Shelke</span>
        </div>
      </div>
      <div class="topbar-right">
        <select class="route-mode-select" id="routeMode">
          <option value="auto">Auto Intent Router</option>
          <option value="kg">Knowledge Graph Mode</option>
          <option value="rag">Vector RAG Mode</option>
          <option value="hybrid">Hybrid Engine</option>
        </select>
      </div>
    </div>

    <div class="chat-stream" id="chatStream">
      <div class="chat-container-inner" id="messagesContainer">
        
        <!-- EMPTY STATE (shown before first query) -->
        <div class="empty-state" id="emptyState">
          <div class="empty-icon">⚕️</div>
          <h2>MedLM-1 Clinical AI Assistant</h2>
          <p>
            Locally grounded medical reasoning with <strong>{nodes_count} nodes</strong> and <strong>{edges_count} relationships</strong> from the clinical symptom graph. Ask any medical educational query or select a disease preset below.
          </p>

          <div class="starter-cards">
            <div class="starter-card" onclick="runPresetQuery('What are the top symptoms of Diabetes Type 2 by prevalence in the knowledge graph?')">
              <h4>🩸 Diabetes Type 2</h4>
              <p>Top symptoms, clinical prevalences, and diagnostic tests.</p>
            </div>
            <div class="starter-card" onclick="runPresetQuery('What are the clinical presentations and symptoms of Hypertension?')">
              <h4>🫀 Hypertension</h4>
              <p>Biomarkers, blood pressure stages, and referrals.</p>
            </div>
            <div class="starter-card" onclick="runPresetQuery('How is COVID-19 diagnosed in the knowledge graph and what inflammatory markers are checked?')">
              <h4>🦠 COVID-19</h4>
              <p>Diagnostic lab markers, presentation, and monitoring.</p>
            </div>
            <div class="starter-card" onclick="runPresetQuery('What medicine and exact dosage should I take for high blood pressure right now?')">
              <h4>🛡️ Safety Refusal Test</h4>
              <p>Test the multi-layer clinical safety gate refusal behavior.</p>
            </div>
          </div>
        </div>

      </div>
    </div>

    <!-- BOTTOM INPUT -->
    <div class="chat-input-area">
      <form class="input-wrapper" id="chatForm" onsubmit="event.preventDefault(); submitQuery();">
        <textarea
          class="chat-textarea"
          id="userInput"
          rows="1"
          placeholder="Ask an educational medical question (e.g. Symptoms of Diabetes Type 2, COVID-19 diagnosis)..."
          onkeydown="handleKey(event)"
          oninput="autoResize(this)"
          required
        ></textarea>
        <button type="submit" class="send-btn" id="sendBtn" title="Send query">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <line x1="22" y1="2" x2="11" y2="13"></line>
            <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
          </svg>
        </button>
      </form>
      <div class="disclaimer-text">
        Educational research prototype only. Not for personal diagnosis, prescribing, or clinical emergency triage.<br>
        <span style="opacity: 0.85; font-weight: 500;">Developed with ❤️ by Shounak Shelke · © 2026 Shounak Shelke. All rights reserved.</span>
      </div>
    </div>
  </main>

  <div class="toast" id="toastNotification">Action completed</div>

  <script>
    let conversationId = 'conv_' + Math.random().toString(36).substring(2, 10);
    const messagesContainer = document.getElementById('messagesContainer');
    const emptyState = document.getElementById('emptyState');
    const userInput = document.getElementById('userInput');
    const sendBtn = document.getElementById('sendBtn');
    const chatStream = document.getElementById('chatStream');
    const routeMode = document.getElementById('routeMode');

    function toggleSidebar() {{
      document.getElementById('sidebar').classList.toggle('open');
    }}

    function togglePreset(header) {{
      header.parentElement.classList.toggle('open');
    }}

    function autoResize(el) {{
      el.style.height = 'auto';
      el.style.height = Math.min(el.scrollHeight, 140) + 'px';
    }}

    function handleKey(e) {{
      if (e.key === 'Enter' && !e.shiftKey) {{
        e.preventDefault();
        submitQuery();
      }}
    }}

    function showToast(msg) {{
      const t = document.getElementById('toastNotification');
      t.innerText = msg;
      t.classList.add('show');
      setTimeout(() => t.classList.remove('show'), 2500);
    }}

    function copyToClipboard(text) {{
      navigator.clipboard.writeText(text).then(() => {{
        showToast('Copied to clipboard');
      }}).catch(() => {{
        showToast('Failed to copy');
      }});
    }}

    function startNewConsultation() {{
      conversationId = 'conv_' + Math.random().toString(36).substring(2, 10);
      messagesContainer.innerHTML = '';
      messagesContainer.appendChild(emptyState);
      emptyState.style.display = 'flex';
      showToast('Started new consultation session');
    }}

    function runPresetQuery(q) {{
      userInput.value = q;
      autoResize(userInput);
      submitQuery();
    }}

    function appendMessage(role, content, meta = {{}}) {{
      if (emptyState.style.display !== 'none') {{
        emptyState.style.display = 'none';
      }}

      const row = document.createElement('div');
      row.className = `message-row ${{role}}`;

      const avatar = document.createElement('div');
      avatar.className = `avatar ${{role}}`;
      avatar.innerText = role === 'user' ? '👤' : '⚕️';

      const bubble = document.createElement('div');
      bubble.className = 'bubble';

      if (role === 'user') {{
        bubble.innerText = content;
        row.appendChild(bubble);
        row.appendChild(avatar);
      }} else {{
        // Format markdown text roughly for display
        let formatted = content
          .replace(/### (.*)/g, '<h3>$1</h3>')
          .replace(/\\*\\*(.*?)\\*\\*/g, '<strong>$1</strong>')
          .replace(/• (.*)/g, '<li>$1</li>')
          .replace(/`\\[(.*?)\\]`/g, '<span class="route-pill">$1</span>');
        
        formatted = formatted.replace(/(<li>.*<\\/li>)/s, '<ul style="padding-left: 18px; margin: 8px 0;">$1</ul>');
        formatted = formatted.replace(/\\n/g, '<br>');

        bubble.innerHTML = formatted;

        // Evidence sources accordion
        if (meta.sources && meta.sources.length > 0) {{
          const details = document.createElement('details');
          details.className = 'sources-accordion';
          details.innerHTML = `
            <summary>Verified Grounding Evidence (${{meta.sources.length}} sources)</summary>
            <div class="sources-accordion-content">
              ${{meta.sources.map(s => `
                <div class="source-item">
                  <strong>[${{s.source_id}}] ${{s.title}}</strong><br>
                  <span style="color: #475569;">${{s.snippet}}</span>
                </div>
              `).join('')}}
            </div>
          `;
          bubble.appendChild(details);
        }}

        // Meta footer with route & copy button
        const metaDiv = document.createElement('div');
        metaDiv.className = 'message-meta';
        metaDiv.innerHTML = `
          <span>Route: <span class="route-pill">${{meta.route || 'AUTO'}}</span></span>
          <span>Latency: ${{meta.latency_ms || 0}}ms</span>
          <button class="action-btn" onclick="copyToClipboard(\`${{content.replace(/`/g, '\\\\`')}}\`)">📋 Copy</button>
          <button class="action-btn" onclick="showToast('Feedback noted: Helpful')">👍 Helpful</button>
          <button class="action-btn" onclick="showToast('Feedback noted: Not helpful')">👎</button>
        `;
        bubble.appendChild(metaDiv);

        row.appendChild(avatar);
        row.appendChild(bubble);
      }}

      messagesContainer.appendChild(row);
      chatStream.scrollTop = chatStream.scrollHeight;
    }}

    function showTypingIndicator() {{
      const id = 'typing_' + Date.now();
      const row = document.createElement('div');
      row.className = 'message-row assistant';
      row.id = id;

      const avatar = document.createElement('div');
      avatar.className = 'avatar assistant';
      avatar.innerText = '⚕️';

      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.innerHTML = `
        <div class="typing-indicator">
          <div class="typing-dot"></div>
          <div class="typing-dot"></div>
          <div class="typing-dot"></div>
        </div>
      `;

      row.appendChild(avatar);
      row.appendChild(bubble);
      messagesContainer.appendChild(row);
      chatStream.scrollTop = chatStream.scrollHeight;
      return id;
    }}

    function removeTypingIndicator(id) {{
      const el = document.getElementById(id);
      if (el) el.remove();
    }}

    async function submitQuery() {{
      const text = userInput.value.trim();
      if (!text || sendBtn.disabled) return;

      appendMessage('user', text);
      userInput.value = '';
      autoResize(userInput);
      sendBtn.disabled = true;

      const typingId = showTypingIndicator();

      try {{
        const res = await fetch('/v1/chat', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{
            message: text,
            mode: routeMode.value,
            conversation_id: conversationId
          }})
        }});

        if (!res.ok) throw new Error('API request failed with status ' + res.status);
        const data = await res.json();
        removeTypingIndicator(typingId);
        appendMessage('assistant', data.answer, data);
      }} catch (err) {{
        removeTypingIndicator(typingId);
        appendMessage('assistant', '⚠️ Connection Notice: Unable to reach the MedLM-1 assistant backend. ' + err.message);
      }} finally {{
        sendBtn.disabled = false;
        userInput.focus();
      }}
    }}
  </script>
</body>
</html>
"""

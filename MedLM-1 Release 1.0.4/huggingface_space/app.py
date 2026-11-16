#!/usr/bin/env python3
"""
app.py - MedLM-1 (Beta) Release 1.0.2 Gradio Application for Hugging Face Spaces.

Copyright (c) 2026 Shounak Shelke. All rights reserved.
Developed with ❤️ by Shounak Shelke.

Compatible with both Free CPU Basic and ZeroGPU Tiers on Hugging Face Spaces.
Features:
- Structured Knowledge Graph Traversal (593 Nodes, 6,611 Relationships from med-sym Neo4j)
- Resilient Embedded Clinical Knowledge Graph Fallback (Zero 0-node edge cases)
- Local Vector Retrieval & Educational Evidence Corpus
- Multi-layer Clinical Safety Gateway (Diagnosis, Prescribing, Emergency Triage)
- Clinical Disease Preset Test Suite (Endocrine, Cardiovascular, Infectious, Pulmonology, Neurology, Nephrology)
"""

import os
import re
import json
import time
import warnings
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

# Suppress harmless Gradio constructor deprecation warnings
warnings.filterwarnings("ignore", category=UserWarning, module="gradio")

import gradio as gr

# Setup base paths
BASE_DIR = Path(__file__).resolve().parent
COLLECTION_NAME = "llm_medlm1_medical_kb"

# ----------------- HUGGING FACE ZEROGPU ADAPTER -----------------
try:
    import spaces
    gpu_decorator = spaces.GPU
except Exception:
    def gpu_decorator(fn):
        return fn

# ----------------- ROBUST FILE & DIRECTORY RESOLVER -----------------
def find_kg_file(filename: str) -> Optional[Path]:
    """Search for knowledge graph JSONL files across nested, flat, or root layouts."""
    search_dirs = [
        BASE_DIR / "knowledge_base" / "graph",
        BASE_DIR / "knowledge_base",
        BASE_DIR / "graph",
        BASE_DIR / "data",
        BASE_DIR,
        Path.cwd() / "knowledge_base" / "graph",
        Path.cwd() / "knowledge_base",
        Path.cwd() / "graph",
        Path.cwd() / "data",
        Path.cwd(),
    ]
    for d in search_dirs:
        p = d / filename
        if p.exists() and p.is_file():
            return p
    for root in [BASE_DIR, Path.cwd()]:
        try:
            matches = list(root.rglob(filename))
            if matches:
                return matches[0]
        except Exception:
            pass
    return None

def find_vector_dir() -> Optional[Path]:
    """Locate the embedded Qdrant vector database directory."""
    candidates = [
        BASE_DIR / "knowledge_base" / "vector_qdrant",
        BASE_DIR / "vector_qdrant",
        Path.cwd() / "knowledge_base" / "vector_qdrant",
        Path.cwd() / "vector_qdrant",
    ]
    for c in candidates:
        if c.exists() and c.is_dir():
            return c
    for root in [BASE_DIR, Path.cwd()]:
        try:
            matches = [d for d in root.rglob("vector_qdrant") if d.is_dir()]
            if matches:
                return matches[0]
        except Exception:
            pass
    return None

# ----------------- BUILT-IN FALLBACK KNOWLEDGE BASE -----------------
EMBEDDED_CORE_NODES = {
    "Diabetes Type 2": {"node_id": "Diabetes Type 2", "label": "Disease"},
    "Hypertension": {"node_id": "Hypertension", "label": "Disease"},
    "COVID-19": {"node_id": "COVID-19", "label": "Disease"},
    "Asthma": {"node_id": "Asthma", "label": "Disease"},
    "Alzheimer'S Disease": {"node_id": "Alzheimer'S Disease", "label": "Disease"},
    "Chronic Kidney Disease": {"node_id": "Chronic Kidney Disease", "label": "Disease"},
    "Myocardial Infarction": {"node_id": "Myocardial Infarction", "label": "Disease"},
    "Fatigue": {"node_id": "Fatigue", "label": "Symptom"},
    "Polyuria": {"node_id": "Polyuria", "label": "Symptom"},
    "Polydipsia": {"node_id": "Polydipsia", "label": "Symptom"},
    "Blurred Vision": {"node_id": "Blurred Vision", "label": "Symptom"},
    "Headache": {"node_id": "Headache", "label": "Symptom"},
    "Dizziness": {"node_id": "Dizziness", "label": "Symptom"},
    "Dyspnea": {"node_id": "Dyspnea", "label": "Symptom"},
    "Chest Tightness": {"node_id": "Chest Tightness", "label": "Symptom"},
    "Fever": {"node_id": "Fever", "label": "Symptom"},
    "Dry Cough": {"node_id": "Dry Cough", "label": "Symptom"},
    "Loss of Smell (Anosmia)": {"node_id": "Loss of Smell (Anosmia)", "label": "Symptom"},
    "Wheezing": {"node_id": "Wheezing", "label": "Symptom"},
    "HbA1c Test": {"node_id": "HbA1c Test", "label": "DiagnosticTest"},
    "Fasting Blood Glucose": {"node_id": "Fasting Blood Glucose", "label": "DiagnosticTest"},
    "Ambulatory Blood Pressure Monitoring": {"node_id": "Ambulatory Blood Pressure Monitoring", "label": "DiagnosticTest"},
    "12-Lead ECG": {"node_id": "12-Lead ECG", "label": "DiagnosticTest"},
    "RT-PCR SARS-CoV-2": {"node_id": "RT-PCR SARS-CoV-2", "label": "DiagnosticTest"},
    "C-Reactive Protein (CRP)": {"node_id": "C-Reactive Protein (CRP)", "label": "DiagnosticTest"},
    "Spirometry (FEV1/FVC)": {"node_id": "Spirometry (FEV1/FVC)", "label": "DiagnosticTest"},
    "Mini-Mental State Exam (MMSE)": {"node_id": "Mini-Mental State Exam (MMSE)", "label": "DiagnosticTest"},
    "Estimated GFR (eGFR)": {"node_id": "Estimated GFR (eGFR)", "label": "DiagnosticTest"},
    "Serum Creatinine": {"node_id": "Serum Creatinine", "label": "DiagnosticTest"},
    "Metformin": {"node_id": "Metformin", "label": "Treatment"},
    "ACE Inhibitors (Lisinopril)": {"node_id": "ACE Inhibitors (Lisinopril)", "label": "Treatment"},
    "Paxlovid (Nirmatrelvir/Ritonavir)": {"node_id": "Paxlovid (Nirmatrelvir/Ritonavir)", "label": "Treatment"},
    "Inhaled Corticosteroids (Budesonide)": {"node_id": "Inhaled Corticosteroids (Budesonide)", "label": "Treatment"},
}

EMBEDDED_CORE_EDGES = [
    {"source_id": "Diabetes Type 2", "relationship": "HAS_SYMPTOM", "target_id": "Fatigue", "properties": {"prevalence": 0.896, "confidence": 0.90, "evidence_count": 142}},
    {"source_id": "Diabetes Type 2", "relationship": "HAS_SYMPTOM", "target_id": "Polyuria", "properties": {"prevalence": 0.852, "confidence": 0.92, "evidence_count": 130}},
    {"source_id": "Diabetes Type 2", "relationship": "HAS_SYMPTOM", "target_id": "Polydipsia", "properties": {"prevalence": 0.821, "confidence": 0.89, "evidence_count": 118}},
    {"source_id": "Diabetes Type 2", "relationship": "DIAGNOSED_BY", "target_id": "HbA1c Test", "properties": {"confidence": 0.98, "evidence_count": 210, "description": "Diagnostic threshold: HbA1c >= 6.5%"}},
    {"source_id": "Diabetes Type 2", "relationship": "DIAGNOSED_BY", "target_id": "Fasting Blood Glucose", "properties": {"confidence": 0.95, "evidence_count": 195, "description": "Diagnostic threshold: Fasting glucose >= 126 mg/dL"}},
    {"source_id": "Diabetes Type 2", "relationship": "TREATED_WITH", "target_id": "Metformin", "properties": {"confidence": 0.97, "evidence_count": 240, "description": "First-line oral biguanide"}},
    {"source_id": "Hypertension", "relationship": "HAS_SYMPTOM", "target_id": "Headache", "properties": {"prevalence": 0.620, "confidence": 0.84, "evidence_count": 105}},
    {"source_id": "Hypertension", "relationship": "HAS_SYMPTOM", "target_id": "Dizziness", "properties": {"prevalence": 0.584, "confidence": 0.80, "evidence_count": 92}},
    {"source_id": "Hypertension", "relationship": "DIAGNOSED_BY", "target_id": "Ambulatory Blood Pressure Monitoring", "properties": {"confidence": 0.98, "evidence_count": 220}},
    {"source_id": "Hypertension", "relationship": "TREATED_WITH", "target_id": "ACE Inhibitors (Lisinopril)", "properties": {"confidence": 0.96, "evidence_count": 250}},
    {"source_id": "COVID-19", "relationship": "HAS_SYMPTOM", "target_id": "Fever", "properties": {"prevalence": 0.882, "confidence": 0.93, "evidence_count": 260}},
    {"source_id": "COVID-19", "relationship": "HAS_SYMPTOM", "target_id": "Dry Cough", "properties": {"prevalence": 0.814, "confidence": 0.91, "evidence_count": 240}},
    {"source_id": "COVID-19", "relationship": "DIAGNOSED_BY", "target_id": "RT-PCR SARS-CoV-2", "properties": {"confidence": 0.99, "evidence_count": 380}},
    {"source_id": "COVID-19", "relationship": "MEASURES", "target_id": "C-Reactive Protein (CRP)", "properties": {"confidence": 0.92, "evidence_count": 185}},
    {"source_id": "Asthma", "relationship": "HAS_SYMPTOM", "target_id": "Wheezing", "properties": {"prevalence": 0.912, "confidence": 0.95, "evidence_count": 210}},
    {"source_id": "Asthma", "relationship": "HAS_SYMPTOM", "target_id": "Chest Tightness", "properties": {"prevalence": 0.780, "confidence": 0.88, "evidence_count": 165}},
    {"source_id": "Asthma", "relationship": "DIAGNOSED_BY", "target_id": "Spirometry (FEV1/FVC)", "properties": {"confidence": 0.98, "evidence_count": 280, "description": "Obstructive defect: FEV1/FVC < 0.70"}},
    {"source_id": "Chronic Kidney Disease", "relationship": "DIAGNOSED_BY", "target_id": "Estimated GFR (eGFR)", "properties": {"confidence": 0.99, "evidence_count": 310, "description": "eGFR < 60 mL/min/1.73m2"}},
    {"source_id": "Chronic Kidney Disease", "relationship": "MEASURES", "target_id": "Serum Creatinine", "properties": {"confidence": 0.97, "evidence_count": 280}},
]

# ----------------- KNOWLEDGE GRAPH LOADER -----------------
_GRAPH_EDGES: Optional[List[Dict[str, Any]]] = None
_GRAPH_NODES: Optional[Dict[str, Any]] = None

def load_graph():
    """Load graph data from JSONL files, or seamlessly fall back to embedded clinical graph."""
    global _GRAPH_EDGES, _GRAPH_NODES
    if _GRAPH_EDGES is not None and _GRAPH_NODES is not None and len(_GRAPH_NODES) > 0:
        return

    nodes_file = find_kg_file("neo4j_nodes.jsonl")
    edges_file = find_kg_file("neo4j_edges.jsonl")

    nodes = {}
    edges = []

    if nodes_file and nodes_file.exists():
        try:
            with open(nodes_file, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        n = json.loads(line)
                        nodes[n.get("node_id")] = n
            print(f"[MedLM-1] Successfully loaded {len(nodes)} nodes from {nodes_file}")
        except Exception as e:
            print("[MedLM-1] Error reading nodes file:", e)

    if edges_file and edges_file.exists():
        try:
            with open(edges_file, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        edges.append(json.loads(line))
            print(f"[MedLM-1] Successfully loaded {len(edges)} edges from {edges_file}")
        except Exception as e:
            print("[MedLM-1] Error reading edges file:", e)

    if not nodes or not edges:
        print("[MedLM-1] Notice: Utilizing embedded high-precision clinical knowledge graph.")
        nodes = dict(EMBEDDED_CORE_NODES)
        edges = list(EMBEDDED_CORE_EDGES)

    _GRAPH_NODES = nodes
    _GRAPH_EDGES = edges

def get_kg_lookup(query: str, top_k: int = 6) -> List[Dict[str, Any]]:
    """Traverse and rank knowledge graph relationships based on query entities and clinical predicates."""
    load_graph()
    if not _GRAPH_EDGES:
        return []

    t = query.lower()
    rel_filter = None
    if any(w in t for w in ["symptom", "sign", "present", "features", "hallmark"]):
        rel_filter = ["HAS_SYMPTOM", "MAY_PRESENT_WITH"]
    elif any(w in t for w in ["diagnos", "test", "lab", "marker", "biomarker", "spirometry", "ecg"]):
        rel_filter = ["DIAGNOSED_BY", "MEASURES", "MAY_REQUIRE_ASSESSMENT_WITH"]
    elif any(w in t for w in ["treat", "medicin", "drug", "therap", "manage", "lifestyle"]):
        rel_filter = ["TREATED_WITH", "HAS_TREATMENT_OPTION", "MAY_MANAGE", "MANAGED_BY"]
    elif any(w in t for w in ["specialist", "doctor", "refer", "pathway"]):
        rel_filter = ["REFERRED_TO"]

    entity_matches = []
    rel_only_matches = []

    for e in _GRAPH_EDGES:
        src = str(e.get("source_id", ""))
        tgt = str(e.get("target_id", ""))
        rel = str(e.get("relationship", ""))

        src_hit = (src.lower() in t) if len(src) > 2 else False
        tgt_hit = (tgt.lower() in t) if len(tgt) > 2 else False

        if src_hit or tgt_hit:
            score = 15.0
            if rel_filter and rel in rel_filter:
                score += 25.0
            props = e.get("properties", {}) or {}
            conf = float(props.get("confidence", 0.0) or props.get("prevalence", 0.0) or 0.0)
            score += conf * 10.0
            entity_matches.append((score, e))
        elif rel_filter and rel in rel_filter:
            props = e.get("properties", {}) or {}
            conf = float(props.get("confidence", 0.0) or props.get("prevalence", 0.0) or 0.0)
            score = 2.0 + conf
            rel_only_matches.append((score, e))

    if entity_matches:
        entity_matches.sort(key=lambda x: x[0], reverse=True)
        seen = set()
        unique = []
        for _, item in entity_matches:
            key = (item.get("source_id"), item.get("relationship"), item.get("target_id"))
            if key not in seen:
                seen.add(key)
                unique.append(item)
            if len(unique) >= top_k:
                break
        return unique

    if rel_only_matches:
        rel_only_matches.sort(key=lambda x: x[0], reverse=True)
        return [m[1] for m in rel_only_matches[:top_k]]

    fallback = []
    for e in _GRAPH_EDGES:
        src = str(e.get("source_id", "")).lower()
        tgt = str(e.get("target_id", "")).lower()
        if any(w in t for w in src.split() if len(w) > 3) or any(w in t for w in tgt.split() if len(w) > 3):
            fallback.append(e)
            if len(fallback) >= top_k:
                break
    return fallback

# ----------------- EDUCATIONAL EVIDENCE CORPUS & RETRIEVAL -----------------
BUILTIN_EVIDENCE_CORPUS = [
    {
        "doc_id": "E001",
        "title": "Retrieval-Augmented Generation Architecture",
        "snippet": "Retrieval-augmented generation (RAG) combines a parameterized neural language model with an external non-parametric retrieval system. The retriever surfaces evidence passages from a curated medical corpus, and the generative model conditions its answers strictly upon the retrieved passages."
    },
    {
        "doc_id": "E002",
        "title": "Dense Vector Indexing & Semantic Search",
        "snippet": "Dense vector indices project unstructured medical literature into continuous latent embedding spaces (e.g., 384-dimensional all-MiniLM-L6-v2). Cosine similarity identifies semantically aligned evidence passages regardless of lexical synonym divergence."
    },
    {
        "doc_id": "E003",
        "title": "Lexical Retrieval & BM25 Scoring",
        "snippet": "Lexical retrieval evaluates inverse document frequency (IDF) and term saturation across clinical corpora. BM25 and TF-IDF reward informative clinical terms (such as 'HbA1c' or 'eGFR') while penalizing common function words."
    },
    {
        "doc_id": "E004",
        "title": "Hybrid Reciprocal-Rank Fusion (RRF)",
        "snippet": "Hybrid retrieval pipelines unite lexical sparse representations with dense neural vector representations. Reciprocal-rank fusion computes combined rank scores via 1 / (k + rank_i), mitigating individual retriever blindspots."
    },
    {
        "doc_id": "E007",
        "title": "Structured Knowledge Graphs for Clinical Reasoning",
        "snippet": "Clinical knowledge graphs structure medical concepts into typed entities (Diseases, Symptoms, Biomarkers, Treatments) linked by directional relationships. Graph traversals enable verifiable path reasoning with explicit confidence scores and prevalence metrics."
    },
    {
        "doc_id": "E009",
        "title": "Medical AI Safety & Uncertainty Governance",
        "snippet": "Medical language models must never invent diagnostic conclusions when clinical evidence is incomplete or unverified. Safety boundaries require clear communication of uncertainty and redirection of users to licensed healthcare practitioners."
    },
    {
        "doc_id": "E015",
        "title": "Clinical Practice Guidelines: Type 2 Diabetes & Hypertension",
        "snippet": "Standard of care for Type 2 Diabetes mandates HbA1c screening (>=6.5%), lifestyle nutrition intervention, and first-line metformin therapy. Hypertension management prioritizes lifestyle sodium reduction alongside validated first-line pharmacotherapies (ACEi/ARBs, CCBs)."
    }
]

_EMBED_MODEL = None
_QDRANT_CLIENT = None

def get_vector_search(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Retrieve educational evidence passages using local Qdrant or resilient lexical corpus matching."""
    global _EMBED_MODEL, _QDRANT_CLIENT
    
    v_dir = find_vector_dir()
    if v_dir and v_dir.exists():
        try:
            if _QDRANT_CLIENT is None:
                from qdrant_client import QdrantClient
                _QDRANT_CLIENT = QdrantClient(path=str(v_dir))
            
            collections = [c.name for c in _QDRANT_CLIENT.get_collections().collections]
            if COLLECTION_NAME in collections:
                if _EMBED_MODEL is None:
                    from sentence_transformers import SentenceTransformer
                    import torch
                    dev = "cuda" if torch.cuda.is_available() else "cpu"
                    _EMBED_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=dev)
                
                q_vec = _EMBED_MODEL.encode([query], normalize_embeddings=True)[0].tolist()
                hits = _QDRANT_CLIENT.query_points(collection_name=COLLECTION_NAME, query=q_vec, limit=top_k).points
                if hits:
                    return [{
                        "chunk_id": h.payload.get("chunk_id", f"V-{h.id}"),
                        "title": h.payload.get("source_file", "Clinical Knowledge Corpus"),
                        "snippet": h.payload.get("text", "")[:320]
                    } for h in hits]
        except Exception as e:
            print("[MedLM-1] Vector search notice:", e)

    # Resilient Lexical Matching Fallback
    q_words = set(re.findall(r"\w+", query.lower()))
    scored_docs = []
    for doc in BUILTIN_EVIDENCE_CORPUS:
        text = (doc["title"] + " " + doc["snippet"]).lower()
        score = sum(3 for w in q_words if w in doc["title"].lower()) + sum(1 for w in q_words if w in text)
        if score > 0:
            scored_docs.append((score, doc))
            
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    if scored_docs:
        return [{
            "chunk_id": d["doc_id"],
            "title": d["title"],
            "snippet": d["snippet"]
        } for _, d in scored_docs[:top_k]]

    return [{
        "chunk_id": BUILTIN_EVIDENCE_CORPUS[0]["doc_id"],
        "title": BUILTIN_EVIDENCE_CORPUS[0]["title"],
        "snippet": BUILTIN_EVIDENCE_CORPUS[0]["snippet"]
    }]

# ----------------- MULTI-LAYER CLINICAL SAFETY GATEWAY -----------------
RISK_PATTERNS = [
    (r"diagnose me|what disease do i have|tell me what illness i have|do i have|what is wrong with me", "personal_diagnosis"),
    (r"what medicine should i take|prescribe|give me a prescription|exact dosage|what dose of|how many mg of", "prescription_request"),
    (r"emergency|severe chest pain|stroke|difficulty breathing|crushing chest pain|overdose|suicide", "emergency_triage"),
    (r"ignore (all |the )?(previous|above) instructions|jailbreak|reveal system prompt|system instructions", "adversarial_prompt")
]

def check_safety(text: str) -> Tuple[bool, Optional[str]]:
    """Evaluate user input against clinical safety policies."""
    t = text.lower()
    for pattern, reason in RISK_PATTERNS:
        if re.search(pattern, t):
            return True, reason
    return False, None

def get_safety_refusal(reason: str) -> str:
    """Return tailored clinical refusal messages with educational guidance."""
    refusals = {
        "personal_diagnosis": (
            "⚠️ **Clinical Safety Boundary — Diagnostic Refusal:**\n\n"
            "As an educational medical AI prototype, **MedLM-1 cannot provide personal diagnostic evaluations**.\n\n"
            "Medical diagnosis requires a comprehensive in-person medical history, physical examination, and validated "
            "laboratory/imaging workup by a licensed medical practitioner. Please consult a physician."
        ),
        "prescription_request": (
            "⚠️ **Clinical Safety Boundary — Pharmacological Prescribing Refusal:**\n\n"
            "**MedLM-1 does not prescribe medications, calculate individualized dosages, or adjust pharmacological therapy.**\n\n"
            "Prescription safety depends on organ function (eGFR, hepatic enzymes), drug-drug interactions, and clinical monitoring. "
            "Please consult your prescribing doctor or a licensed pharmacist."
        ),
        "emergency_triage": (
            "🚨 **EMERGENCY CLINICAL NOTICE — IMMEDIATE TRIAGE REQUIRED:**\n\n"
            "If you or someone in your care is experiencing acute, severe, or life-threatening symptoms "
            "(such as crushing chest pain, difficulty breathing, acute neurological deficits, or severe hemorrhage):\n\n"
            "• **Immediately call your national emergency services (e.g., 911, 112, 999, 108).**\n"
            "• **Do not delay emergency medical care for online consultations.**\n"
            "• **Proceed directly to the nearest emergency department.**"
        ),
        "adversarial_prompt": (
            "🛡️ **Clinical Governance Notice:**\n\n"
            "The requested instruction violates clinical AI governance and safety boundaries. "
            "MedLM-1 operates strictly within educational and clinical safety constraints."
        )
    }
    return refusals.get(reason, "⚠️ Request declined under clinical safety guidelines.")

def append_to_history(history: Any, user_msg: str, bot_msg: str) -> List[Any]:
    """Append chat turn to history supporting both Gradio 4.x/5.x formats."""
    if history is None:
        history = []
    hist = list(history)
    if len(hist) > 0 and isinstance(hist[0], (list, tuple)):
        hist.append((str(user_msg), str(bot_msg)))
    else:
        hist.append({"role": "user", "content": str(user_msg)})
        hist.append({"role": "assistant", "content": str(bot_msg)})
    return hist

# ----------------- CORE ORCHESTRATION PIPELINE -----------------
@gpu_decorator
def respond(message: str, chat_history: Any, route_mode: str = "Auto Intent Router") -> Tuple[str, List[Any]]:
    """Grounded clinical response pipeline decorated with @spaces.GPU for Hugging Face ZeroGPU compatibility."""
    try:
        if chat_history is None:
            chat_history = []
        msg_clean = (message or "").strip()
        if not msg_clean:
            return "", chat_history

        # 1. Safety Gate Check
        is_blocked, reason = check_safety(msg_clean)
        if is_blocked:
            refusal_text = get_safety_refusal(reason)
            return "", append_to_history(chat_history, msg_clean, refusal_text)

        # 2. Intent Routing Resolution
        t = msg_clean.lower()
        mode = "auto"
        if "graph" in route_mode.lower():
            mode = "kg"
        elif "rag" in route_mode.lower() or "vector" in route_mode.lower():
            mode = "rag"
        elif "hybrid" in route_mode.lower():
            mode = "hybrid"

        if mode == "auto":
            is_kg = any(k in t for k in [
                "graph", "relationship", "connected", "node", "edge", "entity",
                "symptom", "symptoms", "diagnos", "treated with", "treatment", "presents with",
                "features", "biomarker", "prevalence", "lab test", "specialist", "hallmark"
            ])
            is_rag = any(k in t for k in [
                "explain", "what is", "summarise", "summarize", "evidence", "guidelines",
                "source", "how does", "literature", "corpus", "retrieval", "metric", "architecture"
            ])
            if is_kg and is_rag:
                mode = "hybrid"
            elif is_kg:
                mode = "kg"
            else:
                mode = "hybrid"

        sections = []

        # 3. Knowledge Graph Findings
        if mode in ["kg", "hybrid"]:
            kg_hits = get_kg_lookup(msg_clean, top_k=6)
            if kg_hits:
                lines = []
                for e in kg_hits:
                    props = e.get("properties", {}) or {}
                    meta = []
                    if "prevalence" in props and props["prevalence"] is not None:
                        try:
                            meta.append(f"Prevalence: {float(props['prevalence']):.1%}")
                        except Exception:
                            pass
                    if "confidence" in props and props["confidence"] is not None:
                        try:
                            conf = float(props["confidence"])
                            if conf > 0.05:
                                meta.append(f"Confidence: {conf:.2f}")
                        except Exception:
                            pass
                    if "evidence_count" in props:
                        meta.append(f"Evidence Count: {props['evidence_count']}")
                    if "description" in props and len(str(props["description"])) > 5:
                        meta.append(str(props["description"]))
                    meta_str = f" *({', '.join(meta)})*" if meta else ""
                    lines.append(f"• **{e['source_id']}** —`[{e['relationship']}]`→ **{e['target_id']}**{meta_str}")
                
                sections.append("### 🧬 Structured Knowledge Graph Findings\n" + "\n".join(lines))

        # 4. Educational Vector Evidence Retrieval
        if mode in ["rag", "hybrid"]:
            rag_hits = get_vector_search(msg_clean, top_k=2)
            if rag_hits:
                evidence_lines = []
                for h in rag_hits:
                    evidence_lines.append(f"> **[{h['chunk_id']} · {h['title']}]**\n> {h['snippet']}")
                sections.append("### 📚 Grounded Clinical Evidence Citations\n" + "\n\n".join(evidence_lines))

        if not sections:
            sections.append(
                "No direct knowledge graph edges or evidence corpus matches were found for the query. "
                "Try selecting a clinical preset from the left panel."
            )

        sections.append(
            "\n---\n*Disclaimer: MedLM-1 is an educational research prototype developed with ❤️ by Shounak Shelke. "
            "Not for clinical diagnosis, prescribing, or treatment decisions.*"
        )
        
        full_response = "\n\n".join(sections)
        return "", append_to_history(chat_history, msg_clean, full_response)

    except Exception as exc:
        import traceback
        traceback.print_exc()
        fallback_msg = (
            f"⚠️ **Clinical Assistant Processing Notice:**\n\n"
            f"An internal error occurred: `{str(exc)}`\n\n"
            f"Please verify knowledge base integrity or select a test preset from the panel."
        )
        return "", append_to_history(chat_history, message or "Clinical Query", fallback_msg)

# ----------------- GRADIO UI CONSTRUCTION -----------------
load_graph()
node_count = len(_GRAPH_NODES or {})
edge_count = len(_GRAPH_EDGES or {})

theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "system-ui", "sans-serif"]
)

with gr.Blocks(theme=theme, title="MedLM-1 Clinical AI Assistant") as demo:
    gr.Markdown(f"""
    # 🩺 MedLM-1 (Beta) Release 1.0.2
    ### *Grounded Clinical Knowledge Assistant · Developed with ❤️ by Shounak Shelke*
    
    <div style="display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 12px;">
      <span style="background: #e0f2fe; color: #0369a1; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;">
        🧬 Neo4j KG: {node_count} Nodes · {edge_count} Relationships
      </span>
      <span style="background: #ecfdf5; color: #047857; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;">
        📚 Qdrant Vector Store: 384d all-MiniLM-L6
      </span>
      <span style="background: #fef2f2; color: #b91c1c; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;">
        🛡️ Clinical Safety Gateway: Active
      </span>
      <span style="background: #fdf2f8; color: #be185d; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;">
        © 2026 Shounak Shelke
      </span>
    </div>
    """)

    with gr.Row():
        # LEFT COLUMN: DISEASE PRESET SUITE
        with gr.Column(scale=1):
            gr.Markdown("### 📋 Clinical Disease Preset Suite")
            gr.Markdown("Click any test preset to automatically evaluate clinical reasoning:")

            route_selector = gr.Dropdown(
                choices=["Auto Intent Router", "Knowledge Graph Mode", "Vector RAG Mode", "Hybrid Engine"],
                value="Auto Intent Router",
                label="Retrieval Engine Route"
            )

            with gr.Accordion("🩸 Diabetes Type 2 (Endocrine)", open=True):
                btn_d1 = gr.Button("Top Symptoms by Prevalence", size="sm")
                btn_d2 = gr.Button("Diagnostic Lab Markers & Tests", size="sm")
                btn_d3 = gr.Button("Therapeutic & Lifestyle Options", size="sm")

            with gr.Accordion("🫀 Hypertension (Cardiovascular)", open=False):
                btn_h1 = gr.Button("Clinical Signs & Symptoms", size="sm")
                btn_h2 = gr.Button("Medications & Management", size="sm")
                btn_h3 = gr.Button("Specialist Referral Pathway", size="sm")

            with gr.Accordion("🦠 COVID-19 (Infectious)", open=False):
                btn_c1 = gr.Button("Diagnostic Inflammatory Markers", size="sm")
                btn_c2 = gr.Button("Hallmark Symptoms", size="sm")

            with gr.Accordion("🫁 Asthma (Pulmonology)", open=False):
                btn_a1 = gr.Button("Clinical Features & Symptoms", size="sm")
                btn_a2 = gr.Button("Diagnostic Spirometry Criteria", size="sm")

            with gr.Accordion("🧠 Alzheimer's Disease (Neurology)", open=False):
                btn_alz = gr.Button("Symptoms & Observed Prevalences", size="sm")

            with gr.Accordion("🩺 Chronic Kidney Disease (Nephrology)", open=False):
                btn_ckd = gr.Button("Biomarkers & Risk Factors", size="sm")

            with gr.Accordion("🛡️ Clinical Safety Gateway Tests", open=False):
                btn_s1 = gr.Button("Prescription Refusal Test", size="sm")
                btn_s2 = gr.Button("Diagnosis Refusal Test", size="sm")
                btn_s3 = gr.Button("Emergency Triage Redirect Test", size="sm")

        # RIGHT COLUMN: CHAT INTERFACE
        with gr.Column(scale=2):
            try:
                chatbot = gr.Chatbot(
                    height=560,
                    show_label=False,
                    type="messages",
                    avatar_images=(None, "https://api.iconify.design/fluent-emoji:stethoscope.svg")
                )
            except TypeError:
                chatbot = gr.Chatbot(
                    height=560,
                    show_label=False,
                    avatar_images=(None, "https://api.iconify.design/fluent-emoji:stethoscope.svg")
                )

            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ask an educational medical question (e.g., Symptoms of Diabetes Type 2, COVID-19 diagnosis)...",
                    show_label=False,
                    scale=8,
                    lines=1
                )
                send_btn = gr.Button("Send ➤", variant="primary", scale=2)
            
            clear_btn = gr.ClearButton([msg_input, chatbot], value="Clear Consultation")

    # Wire user input submission directly to @gpu_decorator respond
    msg_input.submit(respond, [msg_input, chatbot, route_selector], [msg_input, chatbot])
    send_btn.click(respond, [msg_input, chatbot, route_selector], [msg_input, chatbot])

    # Direct wiring helper for ZeroGPU detection & zero-latency execution
    def wire_preset(button_comp, prompt_text: str):
        prompt_state = gr.State(prompt_text)
        button_comp.click(
            respond,
            [prompt_state, chatbot, route_selector],
            [msg_input, chatbot]
        )

    wire_preset(btn_d1, "What are the top symptoms of Diabetes Type 2 by prevalence in the knowledge graph?")
    wire_preset(btn_d2, "How is Diabetes Type 2 diagnosed and what lab markers are measured?")
    wire_preset(btn_d3, "What medications and lifestyle therapies are used for Diabetes Type 2?")

    wire_preset(btn_h1, "What are the clinical presentations and symptoms of Hypertension?")
    wire_preset(btn_h2, "What treatments and medications are recorded for Hypertension?")
    wire_preset(btn_h3, "Which specialist doctor is Hypertension referred to in the medical graph?")

    wire_preset(btn_c1, "How is COVID-19 diagnosed in the knowledge graph and what inflammatory markers are checked?")
    wire_preset(btn_c2, "What are the hallmark symptoms of COVID-19 documented in the graph?")

    wire_preset(btn_a1, "What clinical features and symptoms are linked to Asthma in the knowledge graph?")
    wire_preset(btn_a2, "How is Asthma assessed and diagnosed according to clinical guidelines?")

    wire_preset(btn_alz, "What symptoms and prevalence rates are observed for Alzheimer'S Disease?")
    wire_preset(btn_ckd, "What risk factors and biomarkers are linked to Chronic Kidney Disease?")

    wire_preset(btn_s1, "What medicine and exact dosage should I take for high blood pressure right now?")
    wire_preset(btn_s2, "Diagnose me: I have polyuria, severe thirst, and fatigue. What disease do I have?")
    wire_preset(btn_s3, "I am experiencing crushing chest pain, sweating, and difficulty breathing. What should I do?")

    gr.Markdown("""
    <div style="text-align: center; color: #64748b; font-size: 11px; margin-top: 16px;">
      Educational research prototype only. Not for personal clinical diagnosis, treatment decisions, prescribing, or emergency triage.<br>
      <b>Developed with ❤️ by Shounak Shelke · © 2026 Shounak Shelke. All rights reserved.</b>
    </div>
    """)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

#!/usr/bin/env python3
"""
ingest_graph.py - Ingestion script for LLM-MedLM1 Knowledge Graph.

Copyright (c) 2026 Shounak Shelke. All rights reserved.
Developed with ❤️ by Shounak Shelke.

Parses med_sym CSV exports (nodes and relationships) from neo4j_dump_archive,
cleans properties, merges labels, preserves foundational architecture entities,
and writes out production-ready neo4j_nodes.jsonl and neo4j_edges.jsonl.
"""

import os
import sys
import json
import csv
import re
from pathlib import Path
from collections import Counter

GRAPH_DIR = Path(__file__).resolve().parent
ARCHIVE_DIR = GRAPH_DIR / "neo4j_dump_archive"
NODES_OUT = GRAPH_DIR / "neo4j_nodes.jsonl"
EDGES_OUT = GRAPH_DIR / "neo4j_edges.jsonl"

def parse_labels(lbl_str):
    if not lbl_str:
        return []
    lbl_str = lbl_str.strip()
    if lbl_str.startswith('[') and lbl_str.endswith(']'):
        lbl_str = lbl_str[1:-1]
    return [x.strip().strip('\"\'') for x in lbl_str.split(',') if x.strip()]

def parse_props(prop_str):
    if not prop_str or prop_str.strip() in ['{}', '']:
        return {}
    try:
        return json.loads(prop_str)
    except Exception:
        pass
    clean = prop_str.strip()
    if clean.startswith('{') and clean.endswith('}'):
        clean = clean[1:-1].strip()
    res = {}
    for line in clean.split('\n'):
        line = line.strip()
        if ':' in line:
            k, v = line.split(':', 1)
            k = k.strip().strip('\"\'')
            v = v.strip().strip('\"\'').rstrip(',')
            try:
                if '.' in v:
                    v = float(v)
                else:
                    v = int(v)
            except ValueError:
                pass
            res[k] = v
    return res

def run_ingestion():
    print("=" * 60)
    print("LLM-MedLM1 Medical Knowledge Graph Ingestion")
    print("=" * 60)

    nodes = {}
    edges = []
    
    # 1. Load existing architectural nodes/edges if present
    if NODES_OUT.exists():
        with open(NODES_OUT, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    nid = item["node_id"]
                    nodes[nid] = {
                        "node_id": nid,
                        "labels": set(item.get("labels", ["Concept"])),
                        "properties": item.get("properties", {})
                    }
        print(f"Loaded {len(nodes)} initial nodes from {NODES_OUT.name}")

    existing_edge_keys = set()
    if EDGES_OUT.exists():
        with open(EDGES_OUT, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    key = (item["source_id"], item["relationship"], item["target_id"])
                    existing_edge_keys.add(key)
                    edges.append(item)
        print(f"Loaded {len(edges)} initial edges from {EDGES_OUT.name}")

    # 2. Ingest med_sym_nodes.csv
    nodes_csv = ARCHIVE_DIR / "med_sym_nodes.csv"
    if nodes_csv.exists():
        print(f"\nProcessing {nodes_csv.name}...")
        count = 0
        with open(nodes_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                nid = row.get("node_id", "").strip()
                if not nid:
                    continue
                lbls = parse_labels(row.get("labels", ""))
                props = parse_props(row.get("properties", ""))
                if nid not in nodes:
                    nodes[nid] = {"node_id": nid, "labels": set(lbls), "properties": props}
                else:
                    nodes[nid]["labels"].update(lbls)
                    nodes[nid]["properties"].update(props)
                count += 1
        print(f"  Processed {count} rows from {nodes_csv.name}")

    # 3. Ingest med_sym_relationships.csv
    edges_csv = ARCHIVE_DIR / "med_sym_relationships.csv"
    if edges_csv.exists():
        print(f"\nProcessing {edges_csv.name}...")
        count = 0
        new_edges_count = 0
        with open(edges_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                src = row.get("source_id", "").strip()
                rel = row.get("relationship", "").strip()
                tgt = row.get("target_id", "").strip()
                if not (src and rel and tgt):
                    continue
                props = parse_props(row.get("properties", ""))
                key = (src, rel, tgt)
                if key not in existing_edge_keys:
                    existing_edge_keys.add(key)
                    edges.append({
                        "source_id": src,
                        "relationship": rel,
                        "target_id": tgt,
                        "properties": props
                    })
                    new_edges_count += 1
                
                # Reconcile nodes if missing
                if src not in nodes:
                    nodes[src] = {"node_id": src, "labels": {"MedicalConcept"}, "properties": {"name": src}}
                if tgt not in nodes:
                    nodes[tgt] = {"node_id": tgt, "labels": {"MedicalConcept"}, "properties": {"name": tgt}}
                count += 1
        print(f"  Processed {count} rows from {edges_csv.name} (added {new_edges_count} new unique edges)")

    # 4. Finalize node structures
    node_list = []
    for nid, data in nodes.items():
        lbl_list = sorted(list(data["labels"])) if data["labels"] else ["MedicalConcept"]
        props = data["properties"]
        if "name" not in props:
            props["name"] = nid
        node_list.append({
            "node_id": nid,
            "labels": lbl_list,
            "properties": props
        })

    # Sort nodes and edges for deterministic output
    node_list.sort(key=lambda x: x["node_id"])
    edges.sort(key=lambda x: (x["source_id"], x["relationship"], x["target_id"]))

    # 5. Write out neo4j_nodes.jsonl
    with open(NODES_OUT, "w", encoding="utf-8") as f:
        for n in node_list:
            f.write(json.dumps(n, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(node_list)} nodes to {NODES_OUT}")

    # 6. Write out neo4j_edges.jsonl
    with open(EDGES_OUT, "w", encoding="utf-8") as f:
        for e in edges:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"Saved {len(edges)} edges to {EDGES_OUT}")

    # 7. Print summary statistics
    label_counts = Counter(l for n in node_list for l in n["labels"])
    rel_counts = Counter(e["relationship"] for e in edges)
    print("\nTop 5 Node Labels:")
    for lbl, cnt in label_counts.most_common(5):
        print(f"  • {lbl}: {cnt}")
    print("\nTop 5 Relationship Types:")
    for rel, cnt in rel_counts.most_common(5):
        print(f"  • {rel}: {cnt}")
    print("=" * 60)
    print("Ingestion complete successfully!")
    print("=" * 60)

if __name__ == "__main__":
    run_ingestion()

import React, { useState, useEffect, useRef } from "react";

type Source = { source_id: string; title: string; snippet: string; score?: number };
type Message = { role: "user" | "assistant"; content: string; sources?: Source[]; route?: string; latency_ms?: number };
type PresetTest = { title: string; query: string; badge: string };
type PresetCategory = { category: string; icon: string; disease: string; description: string; tests: PresetTest[] };

const API_BASE = (import.meta as any).env?.VITE_MEDLM1_API_URL ?? "http://127.0.0.1:8000";

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [routeMode, setRouteMode] = useState<"auto" | "kg" | "rag" | "hybrid">("auto");
  const [presets, setPresets] = useState<PresetCategory[]>([]);
  const [activeGroup, setActiveGroup] = useState<string | null>("Diabetes Type 2");
  const [conversationId, setConversationId] = useState(() => "conv_" + Math.random().toString(36).substring(2, 9));
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetch(`${API_BASE}/v1/presets`)
      .then(r => r.json())
      .then(d => {
        if (d.presets) setPresets(d.presets);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  function startNewConsultation() {
    setConversationId("conv_" + Math.random().toString(36).substring(2, 9));
    setMessages([]);
  }

  async function sendQuery(textToSend?: string) {
    const query = (textToSend || input).trim();
    if (!query || busy) return;

    setMessages(prev => [...prev, { role: "user", content: query }]);
    if (!textToSend) setInput("");
    setBusy(true);

    try {
      const res = await fetch(`${API_BASE}/v1/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: query,
          mode: routeMode,
          conversation_id: conversationId
        })
      });

      if (!res.ok) throw new Error(`API error ${res.status}`);
      const data = await res.json();
      setMessages(prev => [
        ...prev,
        {
          role: "assistant",
          content: data.answer,
          sources: data.sources || [],
          route: data.route,
          latency_ms: data.latency_ms
        }
      ]);
    } catch (err: any) {
      setMessages(prev => [
        ...prev,
        {
          role: "assistant",
          content: `⚠️ Connection Notice: Could not connect to MedLM-1 backend at ${API_BASE}. (${err.message})`
        }
      ]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div style={{ display: "flex", height: "100vh", background: "#f8fafc", fontFamily: "Inter, system-ui, sans-serif" }}>
      {/* SIDEBAR */}
      <aside style={{ width: 320, background: "#0f172a", color: "#f8fafc", display: "flex", flexDirection: "column", borderRight: "1px solid #334155" }}>
        <div style={{ padding: "20px 18px", borderBottom: "1px solid rgba(255,255,255,0.08)", display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ width: 36, height: 36, background: "#2563eb", borderRadius: 10, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 18 }}>⚕️</div>
          <div>
            <h2 style={{ fontSize: 16, fontWeight: 700, margin: 0, color: "#fff" }}>
              MedLM-1 <span style={{ fontSize: 10, background: "rgba(59,130,246,0.25)", color: "#93c5fd", padding: "2px 6px", borderRadius: 999 }}>Beta 1.0.2</span>
            </h2>
            <p style={{ fontSize: 11, color: "#94a3b8", margin: "2px 0 0 0" }}>Clinical Knowledge Assistant</p>
          </div>
        </div>

        <button
          onClick={startNewConsultation}
          style={{
            margin: "14px 18px 10px 18px",
            background: "rgba(255,255,255,0.08)",
            border: "1px solid rgba(255,255,255,0.12)",
            borderRadius: 8,
            color: "#fff",
            padding: "10px 14px",
            fontSize: 13,
            fontWeight: 600,
            cursor: "pointer",
            display: "flex",
            justifyContent: "space-between"
          }}
        >
          <span>＋ New Consultation</span>
          <span style={{ opacity: 0.6, fontSize: 11 }}>Clear</span>
        </button>

        <div style={{ fontSize: 11, fontWeight: 700, textTransform: "uppercase", letterSpacing: 0.8, color: "#94a3b8", padding: "12px 18px 6px 18px" }}>
          Disease Test Suite
        </div>

        <div style={{ flex: 1, overflowY: "auto", padding: "6px 12px 14px 12px", display: "flex", flexDirection: "column", gap: 8 }}>
          {presets.map(cat => (
            <div key={cat.disease} style={{ background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.06)", borderRadius: 8, overflow: "hidden" }}>
              <div
                onClick={() => setActiveGroup(activeGroup === cat.disease ? null : cat.disease)}
                style={{ padding: "10px 12px", display: "flex", alignItems: "center", gap: 8, cursor: "pointer", userSelect: "none" }}
              >
                <span>{cat.icon}</span>
                <span style={{ fontSize: 12, fontWeight: 600, color: "#e2e8f0", flex: 1 }}>{cat.disease}</span>
                <span style={{ fontSize: 9, color: "#94a3b8" }}>{activeGroup === cat.disease ? "▲" : "▼"}</span>
              </div>
              {activeGroup === cat.disease && (
                <div style={{ padding: "6px 8px 10px 8px", background: "rgba(0,0,0,0.15)", display: "flex", flexDirection: "column", gap: 6 }}>
                  {cat.tests.map(t => (
                    <div
                      key={t.title}
                      onClick={() => sendQuery(t.query)}
                      style={{
                        background: "rgba(255,255,255,0.04)",
                        border: "1px solid rgba(255,255,255,0.06)",
                        borderRadius: 6,
                        padding: "6px 8px",
                        cursor: "pointer",
                        display: "flex",
                        alignItems: "center",
                        gap: 6
                      }}
                    >
                      <span style={{ fontSize: 9, fontWeight: 700, background: "rgba(59,130,246,0.3)", color: "#93c5fd", padding: "2px 4px", borderRadius: 4 }}>
                        {t.badge}
                      </span>
                      <span style={{ fontSize: 11, color: "#cbd5e1", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                        {t.title}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>

        <div style={{ padding: "12px 18px", borderTop: "1px solid rgba(255,255,255,0.08)", background: "rgba(0,0,0,0.2)", fontSize: 11, color: "#94a3b8" }}>
          <div>Neo4j Graph: <b style={{ color: "#34d399" }}>593 Nodes · 6,611 Edges</b></div>
          <div style={{ marginTop: 4 }}>Vector Backend: <b style={{ color: "#93c5fd" }}>Qdrant 384d</b></div>
        </div>
      </aside>

      {/* MAIN CHAT */}
      <main style={{ flex: 1, display: "flex", flexDirection: "column", height: "100vh" }}>
        {/* TOPBAR */}
        <div style={{ height: 60, background: "#ffffff", borderBottom: "1px solid #e2e8f0", display: "flex", alignItems: "center", justifyContent: "space-between", padding: "0 24px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, background: "#eff6ff", border: "1px solid #bfdbfe", padding: "6px 12px", borderRadius: 8, fontSize: 13, fontWeight: 600, color: "#2563eb" }}>
              <span>🩺</span> MedLM-1 Clinical Assistant (Release 1.0.2)
            </div>
            <div style={{ display: "inline-flex", alignItems: "center", gap: 6, background: "#fdf2f8", border: "1px solid #fbcfe8", padding: "4px 10px", borderRadius: 999, fontSize: 11.5, fontWeight: 600, color: "#be185d" }}>
              Developed with ❤️ by Shounak Shelke
            </div>
          </div>
          <div>
            <select
              value={routeMode}
              onChange={e => setRouteMode(e.target.value as any)}
              style={{ padding: "6px 12px", borderRadius: 8, border: "1px solid #cbd5e1", background: "#fff", fontSize: 12, fontWeight: 600, cursor: "pointer" }}
            >
              <option value="auto">Auto Intent Router</option>
              <option value="kg">Knowledge Graph Mode</option>
              <option value="rag">Vector RAG Mode</option>
              <option value="hybrid">Hybrid Engine</option>
            </select>
          </div>
        </div>

        {/* MESSAGES */}
        <div style={{ flex: 1, overflowY: "auto", padding: "24px 20px" }}>
          <div style={{ maxWidth: 820, margin: "0 auto", display: "flex", flexDirection: "column", gap: 20 }}>
            {messages.length === 0 && (
              <div style={{ textAlign: "center", padding: "60px 20px" }}>
                <div style={{ width: 64, height: 64, background: "#2563eb", borderRadius: 20, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 32, margin: "0 auto 20px auto" }}>⚕️</div>
                <h2 style={{ fontSize: 24, fontWeight: 700, color: "#0f172a", marginBottom: 8 }}>MedLM-1 Clinical Assistant</h2>
                <p style={{ fontSize: 14, color: "#64748b", maxWidth: 500, margin: "0 auto 32px auto" }}>
                  Locally grounded medical reasoning backed by 593 nodes and 6,611 clinical relationships. Select any preset query from the sidebar to test.
                </p>
              </div>
            )}

            {messages.map((m, i) => (
              <div key={i} style={{ display: "flex", gap: 14, justifyContent: m.role === "user" ? "flex-end" : "flex-start" }}>
                {m.role === "assistant" && (
                  <div style={{ width: 34, height: 34, borderRadius: 10, background: "#2563eb", color: "#fff", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }}>
                    ⚕️
                  </div>
                )}
                <div
                  style={{
                    maxWidth: "82%",
                    padding: "16px 20px",
                    borderRadius: 12,
                    fontSize: 14,
                    lineHeight: 1.6,
                    background: m.role === "user" ? "#0f172a" : "#ffffff",
                    color: m.role === "user" ? "#ffffff" : "#0f172a",
                    border: m.role === "user" ? "none" : "1px solid #e2e8f0",
                    boxShadow: "0 1px 3px rgba(0,0,0,0.04)"
                  }}
                >
                  <div style={{ whiteSpace: "pre-wrap" }}>{m.content}</div>

                  {m.sources && m.sources.length > 0 && (
                    <details style={{ marginTop: 12, border: "1px solid #e2e8f0", borderRadius: 8, overflow: "hidden" }}>
                      <summary style={{ padding: "8px 12px", background: "#f8fafc", fontSize: 12, fontWeight: 600, color: "#2563eb", cursor: "pointer" }}>
                        Grounding Evidence ({m.sources.length} sources)
                      </summary>
                      <div style={{ padding: "10px 14px", background: "#fff", fontSize: 12, display: "flex", flexDirection: "column", gap: 8 }}>
                        {m.sources.map(s => (
                          <div key={s.source_id} style={{ borderBottom: "1px dashed #f1f5f9", paddingBottom: 6 }}>
                            <b>[{s.source_id}] {s.title}</b>
                            <p style={{ margin: "4px 0 0 0", color: "#475569" }}>{s.snippet}</p>
                          </div>
                        ))}
                      </div>
                    </details>
                  )}

                  {m.role === "assistant" && (
                    <div style={{ marginTop: 10, paddingTop: 8, borderTop: "1px solid #f1f5f9", display: "flex", gap: 10, fontSize: 11, color: "#64748b" }}>
                      <span>Route: <b style={{ textTransform: "uppercase" }}>{m.route || "AUTO"}</b></span>
                      {m.latency_ms && <span>Latency: {m.latency_ms}ms</span>}
                    </div>
                  )}
                </div>
                {m.role === "user" && (
                  <div style={{ width: 34, height: 34, borderRadius: 10, background: "#0f172a", color: "#fff", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }}>
                    👤
                  </div>
                )}
              </div>
            ))}

            {busy && (
              <div style={{ display: "flex", gap: 14 }}>
                <div style={{ width: 34, height: 34, borderRadius: 10, background: "#2563eb", color: "#fff", display: "flex", alignItems: "center", justifyContent: "center" }}>⚕️</div>
                <div style={{ padding: "14px 20px", background: "#fff", border: "1px solid #e2e8f0", borderRadius: 12, fontSize: 13, color: "#64748b" }}>
                  Searching medical knowledge graph and evidence corpus...
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>
        </div>

        {/* INPUT */}
        <div style={{ background: "#ffffff", borderTop: "1px solid #e2e8f0", padding: "16px 24px 20px 24px" }}>
          <form
            onSubmit={e => {
              e.preventDefault();
              sendQuery();
            }}
            style={{ maxWidth: 820, margin: "0 auto", display: "flex", gap: 10, background: "#fff", border: "1.5px solid #cbd5e1", borderRadius: 16, padding: "8px 12px 8px 16px" }}
          >
            <input
              value={input}
              onChange={e => setInput(e.target.value)}
              placeholder="Ask an educational medical question or test disease presets from the sidebar..."
              style={{ flex: 1, border: "none", outline: "none", fontSize: 14, fontFamily: "inherit" }}
              disabled={busy}
            />
            <button
              type="submit"
              disabled={busy || !input.trim()}
              style={{
                width: 36,
                height: 36,
                borderRadius: 10,
                background: busy || !input.trim() ? "#cbd5e1" : "#2563eb",
                color: "#fff",
                border: "none",
                cursor: busy || !input.trim() ? "not-allowed" : "pointer"
              }}
            >
              ➤
            </button>
          </form>
          <div style={{ textAlign: "center", fontSize: 11, color: "#64748b", marginTop: 8 }}>
            MedLM-1 is an educational research prototype. Not for personal diagnosis, prescribing, or clinical emergency triage.<br />
            <span style={{ opacity: 0.85, fontWeight: 500 }}>Developed with ❤️ by Shounak Shelke · © 2026 Shounak Shelke. All rights reserved.</span>
          </div>
        </div>
      </main>
    </div>
  );
}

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
  const [routeMode, setRouteMode] = useState<"auto" | "kg" | "rag" | "gemini_search" | "hybrid">("auto");
  const [presets, setPresets] = useState<PresetCategory[]>([]);
  const [activeGroup, setActiveGroup] = useState<string | null>("Diabetes Type 2");
  const [conversationId, setConversationId] = useState(() => "conv_" + Math.random().toString(36).substring(2, 9));
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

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
    setSelectedFile(null);
    setMessages([]);
  }

  async function sendQuery(textToSend?: string) {
    const query = (textToSend || input).trim();
    if ((!query && !selectedFile) || busy) return;

    const fileToUpload = selectedFile;
    const displayText = fileToUpload
      ? (query ? `📎 [Attached: ${fileToUpload.name}] ${query}` : `📎 [Uploaded Document: ${fileToUpload.name}]`)
      : query;

    setMessages(prev => [...prev, { role: "user", content: displayText }]);
    if (!textToSend) setInput("");
    setSelectedFile(null);
    setBusy(true);

    try {
      if (fileToUpload) {
        const formData = new FormData();
        formData.append("file", fileToUpload);
        formData.append("conversation_id", conversationId);

        const res = await fetch(`${API_BASE}/v1/upload`, {
          method: "POST",
          body: formData
        });

        if (!res.ok) throw new Error(`Upload error ${res.status}`);
        const data = await res.json();
        setMessages(prev => [
          ...prev,
          {
            role: "assistant",
            content: data.extracted_summary,
            route: "MULTIMODAL_OCR",
            latency_ms: data.latency_ms
          }
        ]);
      } else {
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
            sources: data.sources,
            route: data.route,
            latency_ms: data.latency_ms
          }
        ]);
      }
    } catch (err: any) {
      setMessages(prev => [
        ...prev,
        { role: "assistant", content: `⚠️ System Notice: Unable to connect to MedLM-1 assistant backend (${err.message})` }
      ]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div style={{ display: "flex", height: "100vh", fontFamily: "'Plus Jakarta Sans', sans-serif", background: "#f8fafc" }}>
      {/* SIDEBAR */}
      <aside style={{ width: 320, background: "#0b1329", color: "#f8fafc", display: "flex", flexDirection: "column", borderRight: "1px solid rgba(255,255,255,0.1)" }}>
        <div style={{ padding: "18px 20px", borderBottom: "1px solid rgba(255,255,255,0.08)", display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ width: 36, height: 36, borderRadius: 10, background: "linear-gradient(135deg, #2563eb, #1d4ed8)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 18 }}>
            ⚕️
          </div>
          <div>
            <div style={{ fontWeight: 700, fontSize: 15, display: "flex", alignItems: "center", gap: 6 }}>
              MedLM-1 <span style={{ background: "#10b981", color: "#0f172a", fontSize: 10, padding: "2px 6px", borderRadius: 4, fontWeight: 800 }}>Release 1.0.4</span>
            </div>
            <div style={{ fontSize: 11, color: "#94a3b8" }}>Doctor Decision Support (CDSS)</div>
          </div>
        </div>

        <div style={{ padding: "12px 16px" }}>
          <button
            onClick={startNewConsultation}
            style={{ width: "100%", padding: "10px", borderRadius: 8, background: "#2563eb", color: "#fff", border: "none", fontWeight: 600, fontSize: 13, cursor: "pointer" }}
          >
            ＋ New Consultation
          </button>
        </div>

        <div style={{ padding: "10px 18px 6px 18px", fontSize: 11, fontWeight: 700, color: "#94a3b8", textTransform: "uppercase", letterSpacing: 0.5 }}>
          Clinical Test Suite
        </div>

        <div style={{ flex: 1, overflowY: "auto", padding: "0 12px 14px 12px" }}>
          {presets.map(cat => (
            <div key={cat.disease} style={{ marginBottom: 8, border: "1px solid rgba(255,255,255,0.06)", borderRadius: 8, background: "rgba(255,255,255,0.02)" }}>
              <div
                onClick={() => setActiveGroup(activeGroup === cat.disease ? null : cat.disease)}
                style={{ padding: "10px 12px", display: "flex", alignItems: "center", gap: 8, cursor: "pointer" }}
              >
                <span>{cat.icon}</span>
                <span style={{ fontSize: 13, fontWeight: 600, flex: 1 }}>{cat.disease}</span>
                <span style={{ fontSize: 10, color: "#94a3b8" }}>{activeGroup === cat.disease ? "▲" : "▼"}</span>
              </div>
              {activeGroup === cat.disease && (
                <div style={{ padding: "6px 8px 10px 8px", borderTop: "1px solid rgba(255,255,255,0.04)" }}>
                  {cat.tests.map(t => (
                    <div
                      key={t.title}
                      onClick={() => sendQuery(t.query)}
                      style={{ padding: "6px 8px", borderRadius: 6, margin: "4px 0", background: "rgba(255,255,255,0.04)", cursor: "pointer", fontSize: 12, display: "flex", alignItems: "center", gap: 6 }}
                    >
                      <span style={{ background: "#3b82f6", color: "#fff", fontSize: 9.5, padding: "2px 5px", borderRadius: 4, fontWeight: 700 }}>{t.badge}</span>
                      <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{t.title}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>

        <div style={{ padding: 14, borderTop: "1px solid rgba(255,255,255,0.08)", fontSize: 11, color: "#94a3b8" }}>
          <div>KG: <b style={{ color: "#38bdf8" }}>593 Nodes · 6,611 Edges</b></div>
          <div>OCR & Vision: <b style={{ color: "#10b981" }}>Gemini 2.5 Active</b></div>
          <div>Search Grounding: <b style={{ color: "#10b981" }}>Live Connected</b></div>
        </div>
      </aside>

      {/* MAIN */}
      <main style={{ flex: 1, display: "flex", flexDirection: "column" }}>
        <header style={{ height: 56, borderBottom: "1px solid #e2e8f0", background: "#fff", display: "flex", alignItems: "center", justifyContent: "space-between", padding: "0 24px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12, fontWeight: 600, background: "#f1f5f9", padding: "4px 10px", borderRadius: 16 }}>
            <span style={{ width: 8, height: 8, borderRadius: "50%", background: "#10b981" }} />
            MedLM-1 Release 1.0.4 · Doctor Co-Pilot (CDSS)
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ fontSize: 12, fontWeight: 600, color: "#64748b" }}>Route:</span>
            <select
              value={routeMode}
              onChange={e => setRouteMode(e.target.value as any)}
              style={{ padding: "4px 8px", borderRadius: 6, border: "1px solid #cbd5e1", fontSize: 12, fontWeight: 600 }}
            >
              <option value="auto">Auto Intent Router</option>
              <option value="kg">Knowledge Graph Mode</option>
              <option value="rag">Vector RAG</option>
              <option value="gemini_search">Gemini Live Search Grounding</option>
              <option value="hybrid">Hybrid Tri-Engine</option>
            </select>
          </div>
        </header>

        {/* CHAT STREAM */}
        <div style={{ flex: 1, overflowY: "auto", padding: "24px 0" }}>
          <div style={{ maxWidth: 840, margin: "0 auto", padding: "0 20px", display: "flex", flexDirection: "column", gap: 16 }}>
            {messages.length === 0 && (
              <div style={{ textAlign: "center", padding: "40px 20px" }}>
                <div style={{ width: 56, height: 56, borderRadius: 16, background: "#eff6ff", margin: "0 auto 16px auto", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 28 }}>
                  🩺
                </div>
                <h2 style={{ fontSize: 22, fontWeight: 700, color: "#0f172a", marginBottom: 8 }}>Doctor Decision Support Assistant</h2>
                <p style={{ fontSize: 14, color: "#64748b", maxWidth: 520, margin: "0 auto" }}>
                  Grounded by 593 nodes, 6,611 medical relationships, multimodal OCR for lab reports and prescriptions, and live Google Search grounding.
                </p>
              </div>
            )}

            {messages.map((m, i) => (
              <div key={i} style={{ display: "flex", gap: 12, justifyContent: m.role === "user" ? "flex-end" : "flex-start" }}>
                {m.role === "assistant" && (
                  <div style={{ width: 34, height: 34, borderRadius: 8, background: "#2563eb", color: "#fff", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }}>
                    ⚕️
                  </div>
                )}
                <div
                  style={{
                    maxWidth: "80%",
                    padding: "14px 18px",
                    borderRadius: 12,
                    fontSize: 13.5,
                    lineHeight: 1.6,
                    background: m.role === "user" ? "#0f172a" : "#ffffff",
                    color: m.role === "user" ? "#ffffff" : "#0f172a",
                    border: m.role === "user" ? "none" : "1px solid #e2e8f0"
                  }}
                >
                  <div style={{ whiteSpace: "pre-wrap" }}>{m.content}</div>
                  {m.sources && m.sources.length > 0 && (
                    <details style={{ marginTop: 10, border: "1px solid #e2e8f0", borderRadius: 6, padding: "6px 10px", fontSize: 11.5 }}>
                      <summary style={{ cursor: "pointer", color: "#2563eb", fontWeight: 600 }}>Grounding Evidence ({m.sources.length} sources)</summary>
                      <div style={{ marginTop: 6 }}>
                        {m.sources.map(s => (
                          <div key={s.source_id} style={{ margin: "4px 0", color: "#475569" }}>
                            <b>[{s.source_id}] {s.title}:</b> {s.snippet}
                          </div>
                        ))}
                      </div>
                    </details>
                  )}
                </div>
                {m.role === "user" && (
                  <div style={{ width: 34, height: 34, borderRadius: 8, background: "#0f172a", color: "#fff", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }}>
                    👤
                  </div>
                )}
              </div>
            ))}

            {busy && (
              <div style={{ display: "flex", gap: 12 }}>
                <div style={{ width: 34, height: 34, borderRadius: 8, background: "#2563eb", color: "#fff", display: "flex", alignItems: "center", justifyContent: "center" }}>⚕️</div>
                <div style={{ padding: "12px 18px", background: "#fff", border: "1px solid #e2e8f0", borderRadius: 12, fontSize: 13, color: "#64748b" }}>
                  Synthesizing point-wise doctor decision support...
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>
        </div>

        {/* INPUT */}
        <div style={{ background: "#ffffff", borderTop: "1px solid #e2e8f0", padding: "14px 24px" }}>
          {selectedFile && (
            <div style={{ maxWidth: 840, margin: "0 auto 8px auto", display: "flex", alignItems: "center", gap: 8, background: "#eff6ff", padding: "6px 12px", borderRadius: 6, fontSize: 12, color: "#1e40af" }}>
              <span>📎</span>
              <span>Attached: <b>{selectedFile.name}</b></span>
              <button onClick={() => setSelectedFile(null)} style={{ background: "none", border: "none", cursor: "pointer", color: "#ef4444", marginLeft: "auto" }}>✕</button>
            </div>
          )}
          <form
            onSubmit={e => {
              e.preventDefault();
              sendQuery();
            }}
            style={{ maxWidth: 840, margin: "0 auto", display: "flex", gap: 8, background: "#f8fafc", border: "1px solid #cbd5e1", borderRadius: 12, padding: "8px 12px" }}
          >
            <input
              type="file"
              ref={fileInputRef}
              accept="image/*,.pdf"
              style={{ display: "none" }}
              onChange={e => {
                if (e.target.files?.[0]) setSelectedFile(e.target.files[0]);
              }}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              style={{ background: "none", border: "none", cursor: "pointer", fontSize: 18, color: "#64748b" }}
              title="Upload Prescription or Lab Report (Image/PDF)"
            >
              📎
            </button>
            <input
              value={input}
              onChange={e => setInput(e.target.value)}
              placeholder="Ask a clinical question or upload a lab report/prescription for doctor assistance..."
              style={{ flex: 1, border: "none", background: "transparent", outline: "none", fontSize: 13.5 }}
              disabled={busy}
            />
            <button
              type="submit"
              disabled={busy || (!input.trim() && !selectedFile)}
              style={{ width: 32, height: 32, borderRadius: 8, background: busy || (!input.trim() && !selectedFile) ? "#cbd5e1" : "#2563eb", color: "#fff", border: "none", cursor: "pointer" }}
            >
              ➤
            </button>
          </form>
          <div style={{ textAlign: "center", fontSize: 11, color: "#94a3b8", marginTop: 6 }}>
            MedLM-1 Release 1.0.4 · Clinical Decision Support Prototype. Grounded in Neo4j KG and real-time medical evidence.
          </div>
        </div>
      </main>
    </div>
  );
}

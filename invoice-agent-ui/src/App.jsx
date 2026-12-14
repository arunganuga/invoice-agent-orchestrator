// frontend/src/App.jsx
import { useState, useEffect } from "react";

const API = "http://localhost:8000";

const SAMPLE_INVOICE = `Hi Finance Team,
Please process payment for Acme Corp (Vendor ID: VEND-101) under PO-8841.
Items delivered:
- 10x Cloud Server Racks @ $350.00 each
- 1x Rush Delivery Surcharge @ $1,000.00
Total Due: $4,500.00 (Net-30). Thanks!`;

export default function App() {
  const [threads, setThreads] = useState([]);
  const [activeId, setActiveId] = useState(null);
  const [threadData, setThreadData] = useState(null);
  const [invoiceText, setInvoiceText] = useState(SAMPLE_INVOICE);
  const [loading, setLoading] = useState(false);

  const loadThreads = async () => {
    const res = await fetch(`${API}/threads`);
    const data = await res.json();
    setThreads(data);
  };

  const selectThread = async (id) => {
    setActiveId(id);
    const res = await fetch(`${API}/threads/${id}`);
    setThreadData(await res.json());
  };

  useEffect(() => {
    loadThreads();
  }, []);

  const createNewThread = async () => {
    const title = prompt("Thread title:", `Invoice #${threads.length + 1}`);
    if (!title) return;
    const res = await fetch(`${API}/threads`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
    });
    const created = await res.json();
    await loadThreads();
    selectThread(created.thread_id);
  };

  const deleteThread = async (e, id) => {
    e.stopPropagation();
    await fetch(`${API}/threads/${id}`, { method: "DELETE" });
    if (activeId === id) {
      setActiveId(null);
      setThreadData(null);
    }
    loadThreads();
  };

  const runWorkflow = async () => {
    if (!activeId || !invoiceText.trim()) return;
    setLoading(true);
    try {
      const res = await fetch(`${API}/threads/${activeId}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ raw_invoice_text: invoiceText }),
      });
      setThreadData(await res.json());
      await loadThreads();
    } finally {
      setLoading(false);
    }
  };

  const handleDecision = async (decision) => {
    setLoading(true);
    try {
      const res = await fetch(`${API}/threads/${activeId}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision }),
      });
      setThreadData(await res.json());
      await loadThreads();
    } finally {
      setLoading(false);
    }
  };

  const state = threadData?.state || {};

  return (
    <div style={{ display: "flex", height: "100vh", fontFamily: "system-ui, sans-serif", color: "#111" }}>
      {/* Left Sidebar: Thread Management */}
      <aside style={{ width: 280, borderRight: "1px solid #ddd", padding: 16, background: "#f8f9fa", overflowY: "auto" }}>
        <button
          onClick={createNewThread}
          style={{ width: "100%", padding: "10px", background: "#111", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer", fontWeight: 600 }}
        >
          + New Thread
        </button>

        <div style={{ marginTop: 16, display: "flex", flexDirection: "column", gap: 8 }}>
          {threads.map((t) => (
            <div
              key={t.thread_id}
              onClick={() => selectThread(t.thread_id)}
              style={{
                padding: 10,
                borderRadius: 6,
                cursor: "pointer",
                background: activeId === t.thread_id ? "#e2e8f0" : "#fff",
                border: "1px solid #e2e8f0",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
              }}
            >
              <div>
                <div style={{ fontWeight: 600, fontSize: 14 }}>{t.title}</div>
                <div style={{ fontSize: 11, color: "#555" }}>{t.status}</div>
              </div>
              <button
                onClick={(e) => deleteThread(e, t.thread_id)}
                style={{ background: "none", border: "none", color: "#999", cursor: "pointer" }}
                title="Delete thread"
              >
                ✕
              </button>
            </div>
          ))}
        </div>
      </aside>

      {/* Main Workspace */}
      <main style={{ flex: 1, padding: 24, overflowY: "auto" }}>
        {!activeId ? (
          <p style={{ color: "#666" }}>Select a thread or click <strong>+ New Thread</strong> to start an invoice review.</p>
        ) : (
          <div style={{ maxWidth: 800, margin: "0 auto", display: "flex", flexDirection: "column", gap: 20 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <h2 style={{ margin: 0 }}>Thread: {activeId}</h2>
              <span style={{ padding: "4px 10px", borderRadius: 12, background: "#e2e8f0", fontSize: 12, fontWeight: 600 }}>
                {threadData?.status}
              </span>
            </div>

            {/* Invoice Input (shown if thread hasn't run yet) */}
            {!state.raw_invoice_text && (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <textarea
                  rows={7}
                  value={invoiceText}
                  onChange={(e) => setInvoiceText(e.target.value)}
                  style={{ width: "100%", padding: 12, fontFamily: "monospace", borderRadius: 6, border: "1px solid #ccc" }}
                />
                <button
                  onClick={runWorkflow}
                  disabled={loading}
                  style={{ alignSelf: "flex-start", padding: "10px 20px", background: "#2563eb", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer" }}
                >
                  {loading ? "Running Agents..." : "Submit Invoice to Orchestrator"}
                </button>
              </div>
            )}

            {/* Human-in-the-Loop Interrupt Banner */}
            {threadData?.interrupt && (
              <div style={{ padding: 16, borderRadius: 8, background: "#fef3c7", border: "1px solid #f59e0b" }}>
                <h3 style={{ marginTop: 0, color: "#92400e" }}>Human Review Required</h3>
                <p><strong>Vendor:</strong> {threadData.interrupt.vendor_id} | <strong>Total:</strong> ${threadData.interrupt.total}</p>
                <ul>
                  {threadData.interrupt.discrepancies.map((d, i) => <li key={i}>{d}</li>)}
                </ul>
                <div style={{ display: "flex", gap: 10 }}>
                  <button
                    onClick={() => handleDecision("approve")}
                    disabled={loading}
                    style={{ padding: "8px 16px", background: "#16a34a", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer" }}
                  >
                    Approve & Pay
                  </button>
                  <button
                    onClick={() => handleDecision("reject")}
                    disabled={loading}
                    style={{ padding: "8px 16px", background: "#dc2626", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer" }}
                  >
                    Reject Invoice
                  </button>
                </div>
              </div>
            )}

            {/* Agent State Cards */}
            {state.raw_invoice_text && (
              <div style={{ display: "grid", gap: 12 }}>
                <Section title="1. Raw Invoice" data={state.raw_invoice_text} />
                <Section title={`2. Extracted Data (Attempts: ${state.retry_count})`} data={state.extracted_data} />
                <Section title="3. PO & Contract Audit (Postgres + Pinecone)" data={state.audit_result} />
                <Section title="4. Risk Assessment" data={state.risk_result} />
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}

function Section({ title, data }) {
  if (!data) return null;
  return (
    <div style={{ padding: 14, borderRadius: 8, border: "1px solid #e2e8f0", background: "#fff" }}>
      <h4 style={{ margin: "0 0 8px 0" }}>{title}</h4>
      <pre style={{ margin: 0, fontSize: 12, whiteSpace: "pre-wrap", background: "#f8fafc", padding: 10, borderRadius: 6 }}>
        {typeof data === "string" ? data : JSON.stringify(data, null, 2)}
      </pre>
    </div>
  );
}
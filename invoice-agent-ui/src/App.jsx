// frontend/src/App.jsx
import { useState, useEffect, useCallback } from "react";

const API = "http://localhost:8000";

const SAMPLE_INVOICE = `Hi Finance Team,
Please process payment for Acme Corp (Vendor ID: VEND-101) under PO-8841.
Items delivered:
- 10x Cloud Server Racks @ $350.00 each
- 1x Rush Delivery Surcharge @ $1,000.00
Total Due: $4,500.00 (Net-30). Thanks!`;

const NODE_LABELS = {
  extract: "Extracting invoice details",
  audit: "Auditing PO & vendor contracts",
  risk: "Running risk checks",
  validate: "Running deterministic validation rules",
  pay: "Executing payment",
  escalate: "Preparing human review",
};

function formatActiveNodes(activeNodes) {
  if (!activeNodes || activeNodes.length === 0) return "Processing workflow";
  return activeNodes.map((n) => NODE_LABELS[n] || n).join(" · ");
}

export default function App() {
  const [threads, setThreads] = useState([]);
  const [activeId, setActiveId] = useState(null);
  const [threadData, setThreadData] = useState(null);
  const [invoiceText, setInvoiceText] = useState(SAMPLE_INVOICE);
  const [submitting, setSubmitting] = useState(false);
  const [requestError, setRequestError] = useState(null);

  const loadThreads = useCallback(async () => {
    const res = await fetch(`${API}/threads`);
    if (res.ok) {
      setThreads(await res.json());
    }
  }, []);

  const selectThread = useCallback(async (id) => {
    setActiveId(id);
    setRequestError(null);
    const res = await fetch(`${API}/threads/${id}`);
    if (res.ok) {
      setThreadData(await res.json());
    }
  }, []);

  useEffect(() => {
    loadThreads();
  }, [loadThreads]);

  const isRunning = threadData?.status === "RUNNING";

  // Poll GET /threads/{id} every 1s while the Arq worker is executing the graph
  useEffect(() => {
    if (!activeId || !isRunning) return;

    let cancelled = false;
    const poll = async () => {
      try {
        const res = await fetch(`${API}/threads/${activeId}`);
        if (!res.ok || cancelled) return;
        const data = await res.json();
        if (cancelled) return;
        setThreadData(data);
        if (data.status !== "RUNNING") {
          loadThreads();
        }
      } catch {
        // Ignore transient poll errors; next tick will retry
      }
    };

    const timer = setInterval(poll, 1000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [activeId, isRunning, loadThreads]);

  const createNewThread = async () => {
    const title = prompt("Thread title:", `Invoice #${threads.length + 1}`);
    if (!title) return;
    setRequestError(null);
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
    setSubmitting(true);
    setRequestError(null);
    try {
      const res = await fetch(`${API}/threads/${activeId}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ raw_invoice_text: invoiceText }),
      });
      const data = await res.json();
      if (!res.ok) {
        setRequestError(data.detail || `Request failed (${res.status})`);
        return;
      }
      setThreadData(data);
      await loadThreads();
    } finally {
      setSubmitting(false);
    }
  };

  const handleDecision = async (decision) => {
    setSubmitting(true);
    setRequestError(null);
    try {
      const res = await fetch(`${API}/threads/${activeId}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision }),
      });
      const data = await res.json();
      if (!res.ok) {
        setRequestError(data.detail || `Request failed (${res.status})`);
        return;
      }
      setThreadData(data);
      await loadThreads();
    } finally {
      setSubmitting(false);
    }
  };

  const state = threadData?.state || {};
  const busy = submitting || isRunning;
  const canSubmitInvoice =
    !isRunning &&
    (!state.raw_invoice_text || threadData?.status === "FAILED");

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
                <div style={{ fontSize: 11, color: t.status === "FAILED" ? "#dc2626" : "#555" }}>{t.status}</div>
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

            {/* Live Progress Banner while worker executes */}
            {isRunning && (
              <div style={{ padding: 14, borderRadius: 8, background: "#eff6ff", border: "1px solid #3b82f6", color: "#1d4ed8" }}>
                <strong>Running workflow...</strong>{" "}
                <span>{formatActiveNodes(threadData?.active_nodes)}</span>
              </div>
            )}

            {/* Failure / Error Banner */}
            {(threadData?.status === "FAILED" || requestError) && (
              <div style={{ padding: 14, borderRadius: 8, background: "#fef2f2", border: "1px solid #ef4444", color: "#991b1b" }}>
                <strong>Error:</strong> {requestError || threadData?.error || "Workflow failed. Please retry."}
              </div>
            )}

            {/* Invoice Input (shown for NEW or FAILED threads) */}
            {canSubmitInvoice && (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <textarea
                  rows={7}
                  value={invoiceText}
                  onChange={(e) => setInvoiceText(e.target.value)}
                  style={{ width: "100%", padding: 12, fontFamily: "monospace", borderRadius: 6, border: "1px solid #ccc" }}
                />
                <button
                  onClick={runWorkflow}
                  disabled={busy}
                  style={{ alignSelf: "flex-start", padding: "10px 20px", background: "#2563eb", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer" }}
                >
                  {busy
                    ? "Running Agents..."
                    : threadData?.status === "FAILED"
                      ? "Retry Invoice Orchestrator"
                      : "Submit Invoice to Orchestrator"}
                </button>
              </div>
            )}

            {/* Human-in-the-Loop Interrupt Banner */}
            {threadData?.interrupt && !isRunning && (
              <div style={{ padding: 16, borderRadius: 8, background: "#fef3c7", border: "1px solid #f59e0b" }}>
                <h3 style={{ marginTop: 0, color: "#92400e" }}>Human Review Required</h3>
                <p><strong>Vendor:</strong> {threadData.interrupt.vendor_id} | <strong>Total:</strong> ${threadData.interrupt.total}</p>
                <ul>
                  {threadData.interrupt.discrepancies.map((d, i) => <li key={i}>{d}</li>)}
                </ul>
                <div style={{ display: "flex", gap: 10 }}>
                  <button
                    onClick={() => handleDecision("approve")}
                    disabled={busy}
                    style={{ padding: "8px 16px", background: "#16a34a", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer" }}
                  >
                    Approve & Pay
                  </button>
                  <button
                    onClick={() => handleDecision("reject")}
                    disabled={busy}
                    style={{ padding: "8px 16px", background: "#dc2626", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer" }}
                  >
                    Reject Invoice
                  </button>
                </div>
              </div>
            )}

            {/* Agent State Cards (stream in live as checkpoints land) */}
            {state.raw_invoice_text && (
              <div style={{ display: "grid", gap: 12 }}>
                <Section title="1. Raw Invoice" data={state.raw_invoice_text} />
                <Section title={`2. Extracted Data (Attempts: ${state.retry_count})`} data={state.extracted_data} />
                <Section title="3. Purchase Order Record (Postgres)" data={state.po_record} />
                <Section title="4. Contract Audit (Pinecone + Gemini)" data={state.audit_result} />
                <Section title="5. Risk Assessment" data={state.risk_result} />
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

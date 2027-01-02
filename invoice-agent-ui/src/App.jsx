import { useState, useEffect, useCallback, useRef } from "react";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

const SAMPLE_ESCALATE_INVOICE = `Hi Finance Team,
Please process payment for Acme Corp (Vendor ID: VEND-101) under PO-8841.
Items delivered:
- 10x Cloud Server Racks @ $350.00 each
- 1x Rush Delivery Surcharge @ $1,000.00
Total Due: $4,500.00 (Net-30). Thanks!`;

const SAMPLE_CLEAN_INVOICE = `Invoice #INV-9002
Vendor: Acme Corp (Vendor ID: VEND-101)
Purchase Order: PO-9002
Items:
- 10x Cloud Server Racks @ $350.00 each
Payment Terms: Net-30
Total Due: $3,500.00`;

const OVERRIDE_REASONS = [
  { value: "", label: "Override reason (optional)" },
  { value: "FALSE_POSITIVE_AUDIT", label: "False Positive — AI Auditor too strict" },
  { value: "EXTRACTION_ERROR", label: "Extraction Error — AI misread invoice" },
  { value: "BUSINESS_EXCEPTION", label: "Business Exception — Approved override" },
  { value: "PO_AMENDED", label: "PO Amended / Updated" },
  { value: "OTHER", label: "Other" },
];

const NODE_LABELS = {
  extract: "Extracting invoice details",
  supervisor: "Supervisor routing specialist agents",
  contract_investigator: "Contract & PO Investigator querying MCP tools",
  fraud_risk_agent: "Fraud & Risk Agent checking duplicates & history",
  audit: "Auditing PO & vendor contracts",
  risk: "Running risk checks",
  validate: "Running deterministic Policy Gate",
  pay: "Executing payment",
  escalate: "Preparing human review",
};

const STATUS_STYLES = {
  PAID: { bg: "#dcfce7", color: "#166534" },
  AWAITING_REVIEW: { bg: "#fef3c7", color: "#92400e" },
  RUNNING: { bg: "#dbeafe", color: "#1d4ed8" },
  FAILED: { bg: "#fee2e2", color: "#991b1b" },
  REJECTED: { bg: "#f1f5f9", color: "#475569" },
  NEW: { bg: "#e2e8f0", color: "#334155" },
};

function formatActiveNodes(activeNodes) {
  if (!activeNodes || activeNodes.length === 0) return "Processing workflow";
  return activeNodes.map((n) => NODE_LABELS[n] || n).join(" · ");
}

function inferThreadTitle(rawText, fallbackIndex) {
  const poMatch = rawText.match(/\bPO-[A-Za-z0-9-]+\b/i);
  const vendMatch = rawText.match(/\bVEND-[A-Za-z0-9-]+\b/i);
  if (poMatch && vendMatch) return `${poMatch[0].toUpperCase()} · ${vendMatch[0].toUpperCase()}`;
  if (poMatch) return `Invoice ${poMatch[0].toUpperCase()}`;
  if (vendMatch) return `Invoice ${vendMatch[0].toUpperCase()}`;
  const firstLine = rawText.trim().split("\n")[0].slice(0, 36);
  return firstLine || `Invoice #${fallbackIndex}`;
}

function StatusPill({ status }) {
  const style = STATUS_STYLES[status] || STATUS_STYLES.NEW;
  return (
    <span
      style={{
        padding: "3px 9px",
        borderRadius: 999,
        background: style.bg,
        color: style.color,
        fontSize: 11,
        fontWeight: 700,
        letterSpacing: 0.2,
        flexShrink: 0,
      }}
    >
      {status}
    </span>
  );
}

export default function App() {
  const [threads, setThreads] = useState([]);
  const [activeId, setActiveId] = useState(null);
  const [threadData, setThreadData] = useState(null);
  const [composerText, setComposerText] = useState("");
  const [submittedRawMap, setSubmittedRawMap] = useState({});
  const [reviewer, setReviewer] = useState("");
  const [comment, setComment] = useState("");
  const [overrideReasonCode, setOverrideReasonCode] = useState("");
  const [showRaw, setShowRaw] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [requestError, setRequestError] = useState(null);
  const bottomRef = useRef(null);

  const loadThreads = useCallback(async () => {
    const res = await fetch(`${API}/threads`);
    if (res.ok) {
      setThreads(await res.json());
    }
  }, []);

  const fetchThread = useCallback(async (id, includeRaw = false) => {
    const qs = includeRaw ? "?include_raw=true" : "";
    const res = await fetch(`${API}/threads/${id}${qs}`);
    if (res.ok) {
      setThreadData(await res.json());
    }
  }, []);

  const selectThread = useCallback(
    async (id) => {
      setActiveId(id);
      setShowRaw(false);
      setReviewer("");
      setComment("");
      setOverrideReasonCode("");
      setRequestError(null);
      await fetchThread(id, true);
    },
    [fetchThread]
  );

  const startNewChat = () => {
    setActiveId(null);
    setThreadData(null);
    setComposerText("");
    setReviewer("");
    setComment("");
    setOverrideReasonCode("");
    setRequestError(null);
    setShowRaw(false);
  };

  useEffect(() => {
    loadThreads();
  }, [loadThreads]);

  const isRunning = threadData?.status === "RUNNING";

  useEffect(() => {
    if (!activeId || !isRunning) return;
    let cancelled = false;
    const poll = async () => {
      try {
        const res = await fetch(`${API}/threads/${activeId}?include_raw=true`);
        if (!res.ok || cancelled) return;
        const data = await res.json();
        if (cancelled) return;
        setThreadData(data);
        if (data.status !== "RUNNING") {
          loadThreads();
        }
      } catch {
        // Ignore transient poll errors
      }
    };
    const timer = setInterval(poll, 1000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [activeId, isRunning, loadThreads]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [threadData?.status, threadData?.decisions?.length, threadData?.state?.handoff_history?.length]);

  const deleteThread = async (e, id) => {
    e.stopPropagation();
    await fetch(`${API}/threads/${id}`, { method: "DELETE" });
    if (activeId === id) {
      startNewChat();
    }
    loadThreads();
  };

  const handleSendInvoice = async () => {
    const text = composerText.trim();
    if (!text || submitting || isRunning) return;
    setSubmitting(true);
    setRequestError(null);

    try {
      let targetId = activeId;
      const canReuseActive =
        targetId &&
        (!threadData?.has_invoice || threadData?.status === "FAILED");

      if (!canReuseActive) {
        const title = inferThreadTitle(text, threads.length + 1);
        const createRes = await fetch(`${API}/threads`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title }),
        });
        const created = await createRes.json();
        if (!createRes.ok) {
          setRequestError(created.detail || "Failed to create thread");
          return;
        }
        targetId = created.thread_id;
        setActiveId(targetId);
      }

      setSubmittedRawMap((prev) => ({ ...prev, [targetId]: text }));
      setComposerText("");

      const runRes = await fetch(`${API}/threads/${targetId}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ raw_invoice_text: text }),
      });
      const data = await runRes.json();
      if (!runRes.ok) {
        setRequestError(data.detail || `Request failed (${runRes.status})`);
        return;
      }
      setThreadData(data);
      await loadThreads();
    } finally {
      setSubmitting(false);
    }
  };

  const handleDecision = async (decision) => {
    if (!activeId) return;
    setSubmitting(true);
    setRequestError(null);
    try {
      const res = await fetch(`${API}/threads/${activeId}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          decision,
          reviewer: reviewer.trim() || null,
          comment: comment.trim() || null,
          override_reason_code: overrideReasonCode || null,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setRequestError(data.detail || `Request failed (${res.status})`);
        return;
      }
      setReviewer("");
      setComment("");
      setOverrideReasonCode("");
      setThreadData(data);
      await loadThreads();
    } finally {
      setSubmitting(false);
    }
  };

  const handleAuditReview = async (valid) => {
    if (!activeId) return;
    setSubmitting(true);
    setRequestError(null);
    try {
      const res = await fetch(`${API}/threads/${activeId}/audit-review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          valid,
          reviewer: reviewer.trim() || null,
          comment: comment.trim() || null,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setRequestError(data.detail || `Request failed (${res.status})`);
        return;
      }
      setReviewer("");
      setComment("");
      setThreadData(data);
      await loadThreads();
    } finally {
      setSubmitting(false);
    }
  };

  const state = threadData?.state || {};
  const rawInvoice =
    state.raw_invoice_text || (activeId ? submittedRawMap[activeId] : null);
  const hasInvoice = Boolean(threadData?.has_invoice || rawInvoice);
  const decisions = threadData?.decisions || [];
  const handoffs = state.handoff_history || [];
  const toolTrace = state.tool_trace || [];
  const busy = submitting || isRunning;

  return (
    <div style={{ display: "flex", height: "100vh", fontFamily: "system-ui, -apple-system, sans-serif", color: "#0f172a", background: "#f8fafc" }}>
      {/* Left Sidebar: Chat History */}
      <aside style={{ width: 290, borderRight: "1px solid #e2e8f0", padding: 16, background: "#ffffff", display: "flex", flexDirection: "column", gap: 12 }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
          <strong style={{ fontSize: 15 }}>Invoice Agent</strong>
          <span style={{ fontSize: 11, color: "#64748b" }}>MCP + LangGraph</span>
        </div>

        <button
          onClick={startNewChat}
          style={{
            width: "100%",
            padding: "10px 12px",
            background: "#0f172a",
            color: "#fff",
            border: "none",
            borderRadius: 8,
            cursor: "pointer",
            fontWeight: 600,
            fontSize: 13,
          }}
        >
          + New Invoice Chat
        </button>

        <div style={{ flex: 1, overflowY: "auto", display: "flex", flexDirection: "column", gap: 6 }}>
          {threads.map((t) => (
            <div
              key={t.thread_id}
              onClick={() => selectThread(t.thread_id)}
              style={{
                padding: "10px 12px",
                borderRadius: 8,
                cursor: "pointer",
                background: activeId === t.thread_id ? "#eff6ff" : "#fff",
                border: activeId === t.thread_id ? "1px solid #93c5fd" : "1px solid #e2e8f0",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 8,
              }}
            >
              <div style={{ minWidth: 0 }}>
                <div style={{ fontWeight: 600, fontSize: 13, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {t.title}
                </div>
                <div style={{ fontSize: 11, color: t.status === "FAILED" ? "#dc2626" : "#64748b", marginTop: 2 }}>
                  {t.status}
                  {t.audit_sampled && t.audit_review_valid === null ? " · QA Spot Check" : ""}
                </div>
              </div>
              <button
                onClick={(e) => deleteThread(e, t.thread_id)}
                style={{ background: "none", border: "none", color: "#94a3b8", cursor: "pointer", padding: 4 }}
                title="Delete thread"
              >
                ✕
              </button>
            </div>
          ))}
        </div>
      </aside>

      {/* Main Chat Workspace */}
      <div style={{ flex: 1, display: "flex", flexDirection: "column", minWidth: 0 }}>
        {/* Header */}
        <header style={{ padding: "12px 24px", borderBottom: "1px solid #e2e8f0", background: "#fff", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <div style={{ fontSize: 14, fontWeight: 600, color: "#334155" }}>
            {activeId ? `Thread: ${activeId}` : "New Invoice Review"}
          </div>
          {threadData?.status && <StatusPill status={threadData.status} />}
        </header>

        {/* Scrollable Chat Messages */}
        <main style={{ flex: 1, overflowY: "auto", padding: "24px 24px 16px" }}>
          <div style={{ maxWidth: 820, margin: "0 auto", display: "flex", flexDirection: "column", gap: 16 }}>
            {!hasInvoice && !isRunning ? (
              <div style={{ textAlign: "center", padding: "48px 16px" }}>
                <h2 style={{ margin: "0 0 8px", fontSize: 22 }}>Invoice Agent Orchestrator</h2>
                <p style={{ margin: "0 0 20px", color: "#64748b", fontSize: 14 }}>
                  Paste any raw invoice email or document in the chat box below — a thread is created automatically and audited against ERP POs &amp; vendor contracts.
                </p>
                <div style={{ display: "flex", justifyContent: "center", gap: 10, flexWrap: "wrap" }}>
                  <button
                    onClick={() => setComposerText(SAMPLE_ESCALATE_INVOICE)}
                    style={{ padding: "8px 14px", borderRadius: 999, border: "1px solid #cbd5e1", background: "#fff", color: "#0f172a", cursor: "pointer", fontSize: 12, fontWeight: 600 }}
                  >
                    Load sample: Over-Cap Rush Surcharge (PO-8841)
                  </button>
                  <button
                    onClick={() => setComposerText(SAMPLE_CLEAN_INVOICE)}
                    style={{ padding: "8px 14px", borderRadius: 999, border: "1px solid #cbd5e1", background: "#fff", color: "#0f172a", cursor: "pointer", fontSize: 12, fontWeight: 600 }}
                  >
                    Load sample: Clean Auto-Pay (PO-9002)
                  </button>
                </div>
              </div>
            ) : (
              <>
                {/* User Message Bubble: Submitted Raw Invoice */}
                {rawInvoice && (
                  <div style={{ display: "flex", justifyContent: "flex-end" }}>
                    <div style={{ maxWidth: "80%", background: "#0f172a", color: "#f8fafc", padding: "12px 16px", borderRadius: "14px 14px 4px 14px", fontSize: 13 }}>
                      <div style={{ fontSize: 11, color: "#94a3b8", marginBottom: 6, fontWeight: 600 }}>You · Raw Invoice</div>
                      <pre style={{ margin: 0, whiteSpace: "pre-wrap", fontFamily: "ui-monospace, SFMono-Regular, monospace", fontSize: 12, lineHeight: 1.5 }}>
                        {rawInvoice}
                      </pre>
                    </div>
                  </div>
                )}

                {/* Assistant Live Progress Bubble */}
                {isRunning && (
                  <div style={{ display: "flex", justifyContent: "flex-start" }}>
                    <div style={{ maxWidth: "85%", background: "#eff6ff", border: "1px solid #93c5fd", color: "#1e40af", padding: "12px 16px", borderRadius: "14px 14px 14px 4px", fontSize: 13 }}>
                      <strong>Agent working...</strong> {formatActiveNodes(threadData?.active_nodes)}
                    </div>
                  </div>
                )}

                {/* Error Bubble */}
                {(threadData?.status === "FAILED" || requestError) && (
                  <div style={{ padding: 14, borderRadius: 10, background: "#fef2f2", border: "1px solid #fca5a5", color: "#991b1b", fontSize: 13 }}>
                    <strong>Error:</strong> {requestError || threadData?.error || "Workflow failed. Paste or retry below."}
                  </div>
                )}

                {/* Assistant Agent Analysis Bubble */}
                {(state.extracted_data || handoffs.length > 0 || toolTrace.length > 0) && (
                  <div style={{ display: "flex", justifyContent: "flex-start" }}>
                    <div style={{ width: "100%", background: "#fff", border: "1px solid #e2e8f0", borderRadius: "14px 14px 14px 4px", padding: 16, display: "flex", flexDirection: "column", gap: 12 }}>
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                        <span style={{ fontSize: 12, fontWeight: 700, color: "#475569" }}>Invoice Agent · Analysis</span>
                        {threadData?.status === "PAID" && (
                          <span style={{ fontSize: 12, fontWeight: 600, color: "#166534" }}>
                            Payment scheduled &amp; locked via Redis idempotency
                          </span>
                        )}
                      </div>

                      {/* Agent Handoff Timeline (Multi-Agent Mode) */}
                      {handoffs.length > 0 && (
                        <div style={{ background: "#f8fafc", border: "1px solid #e2e8f0", borderRadius: 8, padding: 12 }}>
                          <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 8, color: "#0f172a" }}>
                            Agent Handoffs ({handoffs.length})
                          </div>
                          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                            {handoffs.map((h, i) => (
                              <div key={i} style={{ fontSize: 12, color: "#334155" }}>
                                <strong>{h.from_agent}</strong> → <strong>{h.to_agent}</strong>: {h.reason}
                                {h.findings?.length > 0 && (
                                  <ul style={{ margin: "4px 0 0 18px", padding: 0, color: "#475569" }}>
                                    {h.findings.map((f, j) => <li key={j}>{f}</li>)}
                                  </ul>
                                )}
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* MCP / ToolGateway Calls Trace */}
                      {toolTrace.length > 0 && (
                        <div style={{ background: "#f8fafc", border: "1px solid #e2e8f0", borderRadius: 8, padding: 12 }}>
                          <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 8, color: "#0f172a" }}>
                            Tool Calls ({toolTrace.length})
                          </div>
                          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                            {toolTrace.map((tc, i) => (
                              <div key={i} style={{ fontSize: 12, fontFamily: "ui-monospace, monospace", color: tc.ok ? "#334155" : "#b91c1c" }}>
                                [{tc.agent_role}] {tc.tool_name}@{tc.tool_version} → {tc.summary} ({tc.latency_ms}ms)
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))", gap: 10 }}>
                        <Card title={`Extracted Data (Attempts: ${state.retry_count ?? 0})`} data={state.extracted_data} />
                        <Card title="Purchase Order (Postgres / MCP)" data={state.po_record} />
                        <Card title="Contract Audit (Pinecone + Gemini)" data={state.audit_result} />
                        <Card title="Risk & Fraud Assessment" data={state.risk_result} />
                      </div>
                    </div>
                  </div>
                )}

                {/* Inline Human-in-the-Loop Action Card */}
                {threadData?.interrupt && !isRunning && (
                  <div style={{ padding: 16, borderRadius: 12, background: "#fffbeb", border: "1px solid #f59e0b" }}>
                    <h3 style={{ margin: "0 0 6px", fontSize: 15, color: "#92400e" }}>Human Review Required</h3>
                    <p style={{ margin: "0 0 8px", fontSize: 13 }}>
                      <strong>Vendor:</strong> {threadData.interrupt.vendor_id} · <strong>Total:</strong> ${threadData.interrupt.total}
                    </p>
                    <ul style={{ margin: "0 0 12px 18px", padding: 0, fontSize: 13 }}>
                      {threadData.interrupt.discrepancies.map((d, i) => <li key={i}>{d}</li>)}
                    </ul>
                    <div style={{ display: "grid", gap: 8, marginBottom: 12 }}>
                      <input
                        type="text"
                        placeholder="Reviewer name or email (optional)"
                        value={reviewer}
                        onChange={(e) => setReviewer(e.target.value)}
                        style={{ padding: 8, borderRadius: 6, border: "1px solid #d97706", background: "#fff", fontSize: 13 }}
                      />
                      <select
                        value={overrideReasonCode}
                        onChange={(e) => setOverrideReasonCode(e.target.value)}
                        style={{ padding: 8, borderRadius: 6, border: "1px solid #d97706", background: "#fff", fontSize: 13 }}
                      >
                        {OVERRIDE_REASONS.map((r) => (
                          <option key={r.value} value={r.value}>{r.label}</option>
                        ))}
                      </select>
                      <input
                        type="text"
                        placeholder="Justification / audit comment (optional)"
                        value={comment}
                        onChange={(e) => setComment(e.target.value)}
                        style={{ padding: 8, borderRadius: 6, border: "1px solid #d97706", background: "#fff", fontSize: 13 }}
                      />
                    </div>
                    <div style={{ display: "flex", gap: 10 }}>
                      <button
                        onClick={() => handleDecision("approve")}
                        disabled={busy}
                        style={{ padding: "8px 16px", background: "#16a34a", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer", fontWeight: 600 }}
                      >
                        Approve &amp; Pay
                      </button>
                      <button
                        onClick={() => handleDecision("reject")}
                        disabled={busy}
                        style={{ padding: "8px 16px", background: "#dc2626", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer", fontWeight: 600 }}
                      >
                        Reject Invoice
                      </button>
                    </div>
                  </div>
                )}

                {/* User Decision Bubbles (Audit Trail) */}
                {decisions.map((d) => (
                  <div key={d.id} style={{ display: "flex", justifyContent: "flex-end" }}>
                    <div style={{ maxWidth: "75%", background: d.decision === "approve" ? "#dcfce7" : "#fee2e2", color: "#0f172a", padding: "10px 14px", borderRadius: "14px 14px 4px 14px", fontSize: 13 }}>
                      <strong>{d.decision.toUpperCase()}</strong>
                      {d.override_reason_code ? ` [${d.override_reason_code}]` : ""}
                      {d.reviewer ? ` · ${d.reviewer}` : ""}
                      <span style={{ color: "#64748b", fontSize: 11, marginLeft: 8 }}>
                        {new Date(d.decided_at).toLocaleString()}
                      </span>
                      {d.comment && <div style={{ marginTop: 4 }}>{d.comment}</div>}
                    </div>
                  </div>
                ))}

                {/* Inline Post-Payment Auto-Pay QA Spot Check Card */}
                {threadData?.status === "PAID" && threadData?.audit_sampled && (
                  <div style={{ padding: 16, borderRadius: 12, background: "#f0f9ff", border: "1px solid #0284c7" }}>
                    <h3 style={{ margin: "0 0 6px", fontSize: 15, color: "#0369a1" }}>QA Spot-Check (Sampled Auto-Pay)</h3>
                    {threadData.audit_review_valid !== null && threadData.audit_review_valid !== undefined ? (
                      <p style={{ margin: 0, fontWeight: 600, fontSize: 13, color: threadData.audit_review_valid ? "#15803d" : "#b91c1c" }}>
                        {threadData.audit_review_valid
                          ? "Confirmed Valid Auto-Pay (logged to Langfuse)"
                          : "Flagged as False Auto-Pay (logged to Langfuse for dataset promotion)"}
                      </p>
                    ) : (
                      <>
                        <p style={{ margin: "0 0 10px", fontSize: 13, color: "#334155" }}>
                          Randomly sampled for post-payment QA to detect false auto-pays.
                        </p>
                        <div style={{ display: "grid", gap: 8, marginBottom: 10 }}>
                          <input
                            type="text"
                            placeholder="Auditor name or email (optional)"
                            value={reviewer}
                            onChange={(e) => setReviewer(e.target.value)}
                            style={{ padding: 8, borderRadius: 6, border: "1px solid #0284c7", background: "#fff", fontSize: 13 }}
                          />
                          <input
                            type="text"
                            placeholder="QA audit notes (optional)"
                            value={comment}
                            onChange={(e) => setComment(e.target.value)}
                            style={{ padding: 8, borderRadius: 6, border: "1px solid #0284c7", background: "#fff", fontSize: 13 }}
                          />
                        </div>
                        <div style={{ display: "flex", gap: 10 }}>
                          <button
                            onClick={() => handleAuditReview(true)}
                            disabled={busy}
                            style={{ padding: "8px 16px", background: "#16a34a", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer", fontWeight: 600 }}
                          >
                            Confirm Valid Auto-Pay
                          </button>
                          <button
                            onClick={() => handleAuditReview(false)}
                            disabled={busy}
                            style={{ padding: "8px 16px", background: "#dc2626", color: "#fff", border: "none", borderRadius: 6, cursor: "pointer", fontWeight: 600 }}
                          >
                            Flag False Auto-Pay
                          </button>
                        </div>
                      </>
                    )}
                  </div>
                )}
              </>
            )}
            <div ref={bottomRef} />
          </div>
        </main>

        {/* Bottom Chat Composer */}
        <footer style={{ padding: "12px 24px 16px", borderTop: "1px solid #e2e8f0", background: "#fff" }}>
          <div style={{ maxWidth: 820, margin: "0 auto", display: "flex", gap: 10, alignItems: "flex-end" }}>
            <textarea
              rows={3}
              placeholder="Paste raw invoice text here to start a new thread (Cmd/Ctrl + Enter to send)..."
              value={composerText}
              onChange={(e) => setComposerText(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                  e.preventDefault();
                  handleSendInvoice();
                }
              }}
              style={{
                flex: 1,
                padding: "10px 12px",
                borderRadius: 10,
                border: "1px solid #cbd5e1",
                fontFamily: "ui-monospace, SFMono-Regular, monospace",
                fontSize: 12,
                resize: "vertical",
                outline: "none",
              }}
            />
            <button
              onClick={handleSendInvoice}
              disabled={busy || !composerText.trim()}
              style={{
                padding: "10px 20px",
                height: 44,
                background: busy || !composerText.trim() ? "#94a3b8" : "#2563eb",
                color: "#fff",
                border: "none",
                borderRadius: 10,
                cursor: busy || !composerText.trim() ? "not-allowed" : "pointer",
                fontWeight: 600,
                fontSize: 13,
              }}
            >
              {busy ? "Running..." : "Send"}
            </button>
          </div>
        </footer>
      </div>
    </div>
  );
}

function Card({ title, data }) {
  if (!data) return null;
  return (
    <div style={{ padding: 12, borderRadius: 8, border: "1px solid #e2e8f0", background: "#f8fafc" }}>
      <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 6, color: "#334155" }}>{title}</div>
      <pre style={{ margin: 0, fontSize: 11, whiteSpace: "pre-wrap", color: "#0f172a" }}>
        {typeof data === "string" ? data : JSON.stringify(data, null, 2)}
      </pre>
    </div>
  );
}

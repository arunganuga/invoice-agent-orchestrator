from prometheus_client import Counter, Histogram

WORKFLOW_RUNS_TOTAL = Counter(
    "invoice_workflow_runs_total",
    "Total completed workflow executions",
    ["action", "outcome"],
)

WORKFLOW_DURATION_SECONDS = Histogram(
    "invoice_workflow_duration_seconds",
    "End-to-end workflow execution latency in seconds",
    ["action"],
)

WORKFLOW_ESCALATIONS_TOTAL = Counter(
    "invoice_workflow_escalations_total",
    "Total workflows escalated for human review",
)

LLM_ERRORS_TOTAL = Counter(
    "invoice_llm_errors_total",
    "Total LLM invocation failures",
    ["operation"],
)

UPSTREAM_ERRORS_TOTAL = Counter(
    "invoice_upstream_errors_total",
    "Total upstream infrastructure failures",
    ["service"],
)

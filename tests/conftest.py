import os

# Keep Langfuse completely disabled and strict msgpack enabled for all test runs.
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"
os.environ.setdefault("DATABASE_URL", "postgresql://user:pass@localhost:5432/test")

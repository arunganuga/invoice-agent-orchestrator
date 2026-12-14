import os
import uuid
from contextlib import asynccontextmanager
from dotenv import load_dotenv
load_dotenv()

from psycopg_pool import ConnectionPool
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from src.graph import build_graph
from langfuse import get_client, propagate_attributes
from langfuse.langchain import CallbackHandler

DB_URL = os.getenv("DATABASE_URL")
pool: ConnectionPool | None = None
graph_app = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pool, graph_app
    with ConnectionPool(DB_URL, min_size=1, max_size=10) as p:
        pool = p
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""CREATE TABLE IF NOT EXISTS workflow_threads (
                    thread_id VARCHAR(50) PRIMARY KEY,
                    title TEXT NOT NULL, 
                    status TEXT NOT NULL DEFAULT 'NEW',
                    created_at TIMESTAMP DEFAULT NOW());
                """)
                conn.commit()

        with PostgresSaver.from_conn_string(DB_URL) as checkpointer:
            checkpointer.setup()
            graph_app = build_graph(checkpointer=checkpointer)
            yield
    

app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CreateThreadReq(BaseModel):
    title: str = "New Invoice Review"

class RunInvoiceReq(BaseModel):
    raw_invoice_text: str

class ResumeReq(BaseModel):
    decision: str

def _update_thread_status(thread_id: str, status: str):
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE workflow_threads SET status=%s WHERE thread_id=%s", (status, thread_id))
        conn.commit()

def _get_thread_snapshot(thread_id: str) -> dict:
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    snapshot = graph_app.get_state(config)
    interrupt_data = None

    if snapshot.next and snapshot.tasks and snapshot.tasks[0].interrupts:
        interrupt_data = snapshot.tasks[0].interrupts[0].value

    values = snapshot.values or {}
    status = "AWAITING_REVIEW" if interrupt_data else values.get("status", "NEW")
    return {
        "thread_id": thread_id,
        "status": status,
        "state": values,
        "interrupt": interrupt_data,
    }


@app.get("/threads")
def list_threads():
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT thread_id, title, status, created_at FROM workflow_threads ORDER BY created_at DESC")
            threads = []
            for (thread_id, title, status, created_at) in cur.fetchall():
                threads.append({
                    "thread_id": thread_id,
                    "title": title,
                    "status": status,
                    "created_at": created_at.isoformat(),
                })
            return threads

 
@app.post("/threads")
def create_thread(req: CreateThreadReq):
    thread_id = f"thread-{uuid.uuid4().hex[:8]}"
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("INSERT INTO workflow_threads(thread_id, title, status) VALUES(%s, %s, 'NEW')", (thread_id, req.title),)
        conn.commit()

    return {"thread_id": thread_id, "title": req.title, "status": "NEW"}


@app.delete("/threads/{thread_id}")
def delete_thread(thread_id: str):
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE from workflow_threads where thread_id=%s", (thread_id,))

        conn.commit()

    return {"message": "Thread deleted", "thread_id": thread_id, "deleted": thread_id}


@app.get("/threads/{thread_id}")
def get_thread(thread_id: str) -> dict:
    return _get_thread_snapshot(thread_id)


@app.post("/threads/{thread_id}/run")
def run_thread(thread_id: str, req: RunInvoiceReq):
    langfuse_handler = CallbackHandler()
    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "callbacks": [langfuse_handler],
    }

    initial_state = {
        "run_id": thread_id,
        "raw_invoice_text": req.raw_invoice_text,
        "extracted_data": None,
        "audit_result": None,
        "risk_result": None,
        "status": "NEW",
        "escalation_reason": None,
        "retry_count": 0,
    }
    with propagate_attributes(session_id=thread_id, tags=["invoice-pipeline", "run"]):
        result = graph_app.invoke(initial_state, config=config)
    
    get_client().flush()
    result = _get_thread_snapshot(thread_id)

    _update_thread_status(thread_id, result["status"])
    return result


@app.post("/threads/{thread_id}/resume")
def resume_thread(thread_id: str, req: ResumeReq):
    if(req.decision.lower() not in ["approve", "reject"]):
        raise HTTPException(status_code=400, detail="decision must be 'approve' or 'reject'")

    langfuse_handler = CallbackHandler()

    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "callbacks": [langfuse_handler]
    }

    with propagate_attributes(session_id=thread_id, tags=["invoice-pipeline", "resume"]):
        graph_app.invoke(Command(resume=req.decision), config=config)

    get_client().flush()
    result = _get_thread_snapshot(thread_id)
    _update_thread_status(thread_id, result["status"])
    return result
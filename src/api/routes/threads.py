import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.deps import get_workflow_service
from src.api.dto import (
    CreateThreadReq,
    CreateThreadResponse,
    DeleteThreadResponse,
    ResumeReq,
    RunInvoiceReq,
    ThreadResponse,
    ThreadSummaryResponse,
)
from src.core.errors import InvalidTransitionError, ThreadNotFoundError
from src.services import WorkflowService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/threads", tags=["threads"])


@router.get("", response_model=list[ThreadSummaryResponse])
def list_threads(service: WorkflowService = Depends(get_workflow_service)):
    return service.list_threads()


@router.post("", response_model=CreateThreadResponse)
def create_thread(
    req: CreateThreadReq,
    service: WorkflowService = Depends(get_workflow_service),
):
    return service.create_thread(req.title)


@router.delete("/{thread_id}", response_model=DeleteThreadResponse)
def delete_thread(
    thread_id: str,
    service: WorkflowService = Depends(get_workflow_service),
):
    try:
        return service.delete_thread(thread_id)
    except ThreadNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{thread_id}", response_model=ThreadResponse)
def get_thread(
    thread_id: str,
    include_raw: bool = Query(default=False),
    service: WorkflowService = Depends(get_workflow_service),
):
    try:
        return service.get_snapshot(thread_id, include_raw=include_raw)
    except ThreadNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/{thread_id}/run",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=ThreadResponse,
)
async def run_thread(
    thread_id: str,
    req: RunInvoiceReq,
    service: WorkflowService = Depends(get_workflow_service),
):
    try:
        return await service.enqueue_run(thread_id, req.raw_invoice_text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ThreadNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to enqueue workflow run for thread_id=%s", thread_id)
        raise HTTPException(status_code=500, detail="Failed to enqueue workflow run") from exc


@router.post(
    "/{thread_id}/resume",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=ThreadResponse,
)
async def resume_thread(
    thread_id: str,
    req: ResumeReq,
    service: WorkflowService = Depends(get_workflow_service),
):
    try:
        return await service.enqueue_resume(
            thread_id,
            req.decision,
            reviewer=req.reviewer,
            comment=req.comment,
        )
    except ThreadNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to enqueue workflow resume for thread_id=%s", thread_id)
        raise HTTPException(status_code=500, detail="Failed to enqueue workflow resume") from exc

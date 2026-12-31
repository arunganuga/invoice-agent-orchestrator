from fastapi import APIRouter, Depends, Query, status

from src.api.deps import get_workflow_service
from src.api.dto import (
    AuditReviewReq,
    CreateThreadReq,
    CreateThreadResponse,
    DeleteThreadResponse,
    ResumeReq,
    RunInvoiceReq,
    ThreadResponse,
    ThreadSummaryResponse,
)
from src.services import WorkflowService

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
    return service.delete_thread(thread_id)


@router.get("/{thread_id}", response_model=ThreadResponse)
def get_thread(
    thread_id: str,
    include_raw: bool = Query(default=False),
    service: WorkflowService = Depends(get_workflow_service),
):
    return service.get_snapshot(thread_id, include_raw=include_raw)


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
    return await service.enqueue_run(thread_id, req.raw_invoice_text)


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
    return await service.enqueue_resume(
        thread_id,
        req.decision,
        reviewer=req.reviewer,
        comment=req.comment,
        override_reason_code=req.override_reason_code,
    )


@router.post(
    "/{thread_id}/audit-review",
    response_model=ThreadResponse,
)
def audit_review_thread(
    thread_id: str,
    req: AuditReviewReq,
    service: WorkflowService = Depends(get_workflow_service),
):
    return service.record_audit_review(
        thread_id,
        valid=req.valid,
        reviewer=req.reviewer,
        comment=req.comment,
    )

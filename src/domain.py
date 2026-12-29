from enum import StrEnum


class WorkflowStatus(StrEnum):
    NEW = "NEW"
    RUNNING = "RUNNING"
    EXTRACTED = "EXTRACTED"
    APPROVED = "APPROVED"
    ESCALATE = "ESCALATE"
    AWAITING_REVIEW = "AWAITING_REVIEW"
    HUMAN_APPROVED = "HUMAN_APPROVED"
    REJECTED = "REJECTED"
    PAID = "PAID"
    DUPLICATE_BLOCKED = "DUPLICATE_BLOCKED"
    FAILED = "FAILED"


class Decision(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"


class ThreadNotFoundError(Exception):
    def __init__(self, thread_id: str) -> None:
        self.thread_id = thread_id
        super().__init__(f"Thread '{thread_id}' not found")


class InvalidTransitionError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)

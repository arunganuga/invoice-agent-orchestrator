class ThreadNotFoundError(Exception):
    def __init__(self, thread_id: str) -> None:
        self.thread_id = thread_id
        super().__init__(f"Thread '{thread_id}' not found")


class InvalidTransitionError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)

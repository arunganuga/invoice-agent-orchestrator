import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.core.observability import reset_request_id, set_request_id

REQUEST_ID_HEADER = b"x-request-id"


class RequestIdMiddleware:
    """Pure ASGI middleware that propagates or generates X-Request-ID via contextvars."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = None
        for key, value in scope.get("headers", []):
            if key.lower() == REQUEST_ID_HEADER:
                decoded = value.decode("latin-1").strip()
                if decoded:
                    request_id = decoded
                break

        if not request_id:
            request_id = uuid.uuid4().hex

        token = set_request_id(request_id)

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((REQUEST_ID_HEADER, request_id.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            reset_request_id(token)

from fastapi import Depends, Request

from src.core.container import AppContainer
from src.services import WorkflowService


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_workflow_service(
    container: AppContainer = Depends(get_container),
) -> WorkflowService:
    return container.workflow_service

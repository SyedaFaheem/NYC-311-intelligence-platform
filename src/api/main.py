"""FastAPI application entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict

from src.api.config import APISettings, get_settings
from src.api.lifecycle import managed_model_lifespan
from src.api.routers.forecast import router as forecast_router
from src.api.routers.resolution import router as resolution_router
from src.api.routers.anomaly import router as anomaly_router
from src.api.routers.metadata import router as metadata_router
from src.api.routers.health import router as health_router


class ApplicationOverview(BaseModel):
    """Public application overview response."""

    model_config = ConfigDict(extra="forbid")

    project_name: str
    api_title: str
    api_version: str
    api_prefix: str
    status: str
    environment: str
    production_ready: bool
    models_initialized: bool
    public_deployment_enabled: bool
    documentation_url: str
    redoc_url: str
    openapi_url: str
    message: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and release application-level state."""

    app.state.lifecycle_status = "running"
    app.state.models_initialized = False

    try:
        yield

    finally:
        app.state.models_initialized = False
        app.state.lifecycle_status = "stopped"



from src.api.exceptions import register_exception_handlers
from src.api.logging_config import configure_api_logging
from src.api.middleware import RequestProtectionMiddleware

from src.api.documentation import install_openapi_documentation

def create_app(settings: APISettings | None = None) -> FastAPI:
    """Create an independently configurable API application."""

    settings = settings if settings is not None else get_settings()

    application = FastAPI(
        title=settings.api_title,
        version=settings.api_version,
        description=settings.description,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=managed_model_lifespan
    )

    application.state.settings = settings
    application.state.lifecycle_status = "created"
    application.state.models_initialized = False

    @application.get(
        "/",
        response_model=ApplicationOverview,
        tags=["System"],
        summary="Application overview"
    )
    def application_overview(
        request: Request
    ) -> ApplicationOverview:

        current_settings = request.app.state.settings

        return ApplicationOverview(
            project_name=current_settings.project_name,
            api_title=current_settings.api_title,
            api_version=current_settings.api_version,
            api_prefix=current_settings.api_prefix,
            status=request.app.state.lifecycle_status,
            environment=current_settings.environment,
            production_ready=current_settings.production_ready,
            models_initialized=request.app.state.models_initialized,
            public_deployment_enabled=(
                current_settings.public_deployment_enabled
            ),
            documentation_url="/docs",
            redoc_url="/redoc",
            openapi_url="/openapi.json",
            message=(
                "API available. "
                "All planned application endpoints registered. Model availability depends on runtime state."
            )
        )

    application.include_router(
        forecast_router,
        prefix=settings.api_prefix
    )

    application.include_router(
        resolution_router,
        prefix=settings.api_prefix
    )

    application.include_router(
        anomaly_router,
        prefix=settings.api_prefix
    )


    application.include_router(health_router)

    application.include_router(
        metadata_router,
        prefix=settings.api_prefix
    )


    configure_api_logging()

    register_exception_handlers(application)

    application.add_middleware(
        RequestProtectionMiddleware,
        max_request_body_bytes=(
            settings.max_request_body_bytes
        ),
    )

    install_openapi_documentation(application)
    return application


app = create_app()

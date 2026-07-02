import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from app.models.catalog import Assessment
from app.models.conversation import ConversationMessage
from app.services.catalog import CatalogService
from app.services.conversation import ConversationPolicy


logger = logging.getLogger(__name__)
CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "shl_product_catalog.json"


class ChatRequest(BaseModel):
    """Incoming chat payload for the assessment conversation endpoint."""

    model_config = ConfigDict(extra="forbid")

    messages: list[ConversationMessage]


class RecommendationOut(BaseModel):
    """Serialized recommendation payload returned to the client."""

    model_config = ConfigDict(extra="forbid")

    name: str = ""
    url: str = ""
    test_type: str = ""


class ChatResponse(BaseModel):
    """Response model for the chat endpoint."""

    model_config = ConfigDict(extra="forbid")

    reply: str
    recommendations: list[RecommendationOut] = Field(default_factory=list)
    end_of_conversation: bool = False


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Initialize process-wide, read-only application resources."""

    catalog_service = CatalogService.from_json_file(CATALOG_PATH)
    application.state.catalog_service = catalog_service
    application.state.conversation_policy = ConversationPolicy(catalog_service)
    logger.info(
        "Loaded %d assessments from %s",
        catalog_service.structure.record_count,
        catalog_service.source_path,
    )
    yield


app = FastAPI(lifespan=lifespan)

# Middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust this as needed for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# @app.get("/")
# def read_root() -> dict[str, str]:
#     return {"message": "Welcome to the FastAPI application!"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    catalog_service = getattr(request.app.state, "catalog_service", None)
    conversation_policy = getattr(request.app.state, "conversation_policy", None)

    if not isinstance(catalog_service, CatalogService):
        catalog_service = CatalogService.from_json_file(CATALOG_PATH)
    if not isinstance(conversation_policy, ConversationPolicy):
        conversation_policy = ConversationPolicy(catalog_service)

    result = conversation_policy.respond(payload.messages)
    return ChatResponse(
        reply=result.reply,
        recommendations=[
            RecommendationOut(
                name=assessment.name,
                url=assessment.link,
                test_type=_primary_test_type(assessment),
            )
            for assessment in result.recommendations
        ],
        end_of_conversation=result.end_of_conversation,
    )


def _primary_test_type(assessment: Assessment) -> str:
    if assessment.keys:
        return ", ".join(assessment.keys)
    return ""

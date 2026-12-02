from typing import cast

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel

from src.domain.ports import DocumentCatalog
from src.interfaces.dependencies.security import enforce_request_limit
from src.interfaces.schemas.query import ProvenanceResponse, provenance_response

router = APIRouter(tags=["documents"], dependencies=[Depends(enforce_request_limit)])


class DocumentResponse(BaseModel):
    title: str
    provenance: ProvenanceResponse | None


class DocumentsResponse(BaseModel):
    items: list[DocumentResponse]
    next_offset: int | None


@router.get("/documents")
async def list_documents(
    request: Request,
    offset: int = Query(default=0, ge=0, le=2_147_483_647),
    limit: int = Query(default=25, ge=1, le=100),
    q: str = Query(default="", max_length=200),
) -> DocumentsResponse:
    catalog = cast(DocumentCatalog, request.app.state.document_catalog)
    documents = await catalog.list_current(offset, limit + 1, q.strip())
    return DocumentsResponse(
        items=[
            DocumentResponse(
                title=document.title,
                provenance=provenance_response(document.provenance),
            )
            for document in documents[:limit]
        ],
        next_offset=offset + limit if len(documents) > limit else None,
    )

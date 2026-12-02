import hmac
from typing import cast

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import SecretStr

from src.application.answer.quality_summary import MAX_SUMMARY_DAYS, GetQualitySummary
from src.interfaces.dependencies.security import enforce_request_limit
from src.interfaces.schemas.quality import QualitySummaryResponse

router = APIRouter(
    prefix="/quality", tags=["quality"], dependencies=[Depends(enforce_request_limit)]
)


def authorize_quality(
    request: Request,
    key: str | None = Header(default=None, alias="X-Quality-Key", max_length=200),
) -> GetQualitySummary:
    """Sin QUALITY_ACCESS_KEY el panel no existe (404); con ella, la clave es obligatoria."""
    expected = cast(SecretStr | None, request.app.state.quality_access_key)
    use_case = cast(
        GetQualitySummary | None, getattr(request.app.state, "quality_summary", None)
    )
    if expected is None or use_case is None:
        raise HTTPException(status_code=404, detail="Not Found")
    if key is None or not hmac.compare_digest(
        key.encode(), expected.get_secret_value().encode()
    ):
        raise HTTPException(status_code=401, detail="Clave de acceso no válida.")
    return use_case


@router.get("/summary", response_model=QualitySummaryResponse)
async def quality_summary(
    days: int = Query(default=7, ge=1, le=MAX_SUMMARY_DAYS),
    use_case: GetQualitySummary = Depends(authorize_quality),
) -> QualitySummaryResponse:
    return QualitySummaryResponse.from_entity(await use_case.execute(days))

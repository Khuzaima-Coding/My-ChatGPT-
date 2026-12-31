from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.dependencies import get_app_settings
from config.settings import Settings
from schemas.models import ModelItemResponse, ModelsListResponse

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=ModelsListResponse)
async def list_models(settings: Settings = Depends(get_app_settings)) -> ModelsListResponse:
    cfg = settings.load_models_config()
    return ModelsListResponse(
        default=cfg.default,
        models=[ModelItemResponse(id=m.id, label=m.label) for m in cfg.models],
    )

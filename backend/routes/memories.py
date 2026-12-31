from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from backend.dependencies import get_memory_service, get_user_id
from schemas.memories import CreateMemoryRequest, MemoryResponse, UpdateMemoryRequest
from services.memory_service import MemoryService

router = APIRouter(prefix="/memories", tags=["memories"])


@router.get("", response_model=list[MemoryResponse])
async def list_memories(
    user_id: str = Depends(get_user_id),
    service: MemoryService = Depends(get_memory_service),
) -> list[MemoryResponse]:
    rows = await service.list_memories(user_id=user_id)
    return [
        MemoryResponse(
            memory_id=r.memory_id,
            memory_content=r.memory_content,
            created_at=r.created_at,
            updated_at=r.updated_at,
        )
        for r in rows
    ]


@router.post("", response_model=MemoryResponse, status_code=status.HTTP_201_CREATED)
async def add_memory(
    body: CreateMemoryRequest,
    user_id: str = Depends(get_user_id),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryResponse:
    row = await service.add_memory(user_id=user_id, content=body.memory_content)
    return MemoryResponse(
        memory_id=row.memory_id,
        memory_content=row.memory_content,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


@router.patch("/{memory_id}", response_model=MemoryResponse)
async def update_memory(
    memory_id: str,
    body: UpdateMemoryRequest,
    user_id: str = Depends(get_user_id),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryResponse:
    row = await service.update_memory(
        user_id=user_id,
        memory_id=memory_id,
        content=body.memory_content,
    )
    return MemoryResponse(
        memory_id=row.memory_id,
        memory_content=row.memory_content,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


@router.delete("/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_memory(
    memory_id: str,
    user_id: str = Depends(get_user_id),
    service: MemoryService = Depends(get_memory_service),
) -> Response:
    await service.delete_memory(user_id=user_id, memory_id=memory_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)

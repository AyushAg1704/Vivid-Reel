# src/api/routes/health.py
from fastapi import APIRouter

router = APIRouter(prefix="/healthz", tags=["Health"])

@router.get("/")
def health_check():
    return {"status": "ok"}

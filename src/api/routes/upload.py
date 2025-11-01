# src/api/routes/upload.py
from fastapi import APIRouter

router = APIRouter(prefix="/upload", tags=["Upload"])

@router.post("/")
def upload_video():
    return {"message": "Upload endpoint ready"}

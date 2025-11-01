# Path: src/api/routes/process.py
from fastapi import APIRouter, File, UploadFile, BackgroundTasks
from pathlib import Path
import shutil
import uuid
from src.pipeline import run_full_pipeline

router = APIRouter(prefix="/process", tags=["Process"])

TEMP_UPLOAD_DIR = Path("temp/uploads")
TEMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# This will store job statuses (very simple version)
job_status_db = {}

@router.post("/")
async def create_highlight_job(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    
    job_id = str(uuid.uuid4())
    
    # Save the uploaded file to a temporary location
    input_path = TEMP_UPLOAD_DIR / f"{job_id}_{file.filename}"
    with input_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    job_status_db[job_id] = {"status": "processing", "filename": file.filename}

    # Add the long-running task to the background
    background_tasks.add_task(run_full_pipeline, input_path, job_id)

    return {
        "message": "Video processing started.",
        "job_id": job_id,
        "status_url": f"/process/status/{job_id}"
    }

@router.get("/status/{job_id}")
async def get_job_status(job_id: str):
    status_info = job_status_db.get(job_id)
    if not status_info:
        return {"error": "Job not found"}, 404

    if status_info["status"] == "processing":
        # Check if the output file exists yet
        output_file = Path(f"outputs/{job_id}_highlight.mp4")
        if output_file.exists():
            status_info["status"] = "complete"
            status_info["result_url"] = f"/outputs/{job_id}_highlight.mp4"
            
    return status_info
import os
import shutil
import uuid
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from typing import List
from fastapi.responses import FileResponse
import analysis

app = FastAPI(
    title="VividReel API",
    description="An AI system that automatically transforms raw event footage into cinematic videos."
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

class ProcessRequest(BaseModel):
    session_id: str

@app.get("/")
def read_root():
    return {"message": "Welcome to the VividReel API!"}


@app.post("/upload/")
async def create_upload_videos(
    event_type: str = Form(...), 
    files: List[UploadFile] = File(...)
):
    
    session_id = str(uuid.uuid4())
    session_path = os.path.join(UPLOAD_DIR, session_id)
    os.makedirs(session_path, exist_ok=True)
    
    try:
        with open(os.path.join(session_path, "event.txt"), "w") as f:
            f.write(event_type)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save event type: {e}")
        
    filenames = []
    
    for file in files:
        filename = file.filename
        file_path = os.path.join(session_path, filename)
        
        try:
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            filenames.append(filename)
        finally:
            file.file.close()

    return {
        "message": f"Successfully uploaded {len(filenames)} files for event: {event_type}",
        "session_id": session_id,
        "filenames": filenames
    }

@app.post("/process/")
async def process_videos(request: ProcessRequest):
    
    session_path = os.path.join(UPLOAD_DIR, request.session_id)
    if not os.path.isdir(session_path):
        raise HTTPException(status_code=404, detail="Session not found. Invalid session_id.")

    try:
        with open(os.path.join(session_path, "event.txt"), "r") as f:
            event_type = f.read().strip()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Event type not found for this session.")
    
    
    print(f"Processing session {request.session_id} for event: {event_type}")
    try:
        
        all_scene_files = analysis.split_videos_into_scenes(session_path)
        if not all_scene_files:
            raise HTTPException(status_code=500, detail="No scenes were created. Check video files.")

        best_scene_files = analysis.select_best_scenes(all_scene_files)
        if not best_scene_files:
            raise HTTPException(status_code=404, detail="No good quality scenes were found. Try different videos.")
        
        final_filename = analysis.create_final_video(
            session_path, 
            best_scene_files, 
            event_type
        )
        
        download_url = f"/download/{request.session_id}/{final_filename}"
        
        return {
            "message": "Processing complete! Your video is ready.",
            "session_id": request.session_id,
            "event_type": event_type,
            "total_scenes_found": len(all_scene_files),
            "best_scenes_selected": len(best_scene_files),
            "final_video_filename": final_filename,
            "download_url": download_url
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during processing: {e}")


@app.get("/download/{session_id}/{filename}")
async def download_video(session_id: str, filename: str):
    
    file_path = os.path.join(UPLOAD_DIR, session_id, filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found.")
    
    return FileResponse(
        file_path, 
        media_type="video/mp4", 
        filename=filename
    )
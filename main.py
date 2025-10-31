import os
import shutil
import uuid
import glob
import joblib
import cv2
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from typing import List
from fastapi.responses import FileResponse
import analysis
from enum import Enum  # Import Enum

app = FastAPI(
    title="VividReel API",
    description="An AI system that automatically transforms raw event footage into cinematic videos."
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- Define the allowed list of moods ---
class Mood(str, Enum):
    energetic = "Energetic"
    nostalgic = "Nostalgic"
    classic = "Classic"
    cinematic = "Cinematic"
    ambient = "Ambient"

# --- NEW: Define the allowed list of event types ---
class EventType(str, Enum):
    wedding = "Wedding"
    birthday = "Birthday"
    travel = "Travel"
    party = "Party"
    other = "Other"

class ProcessRequest(BaseModel):
    session_id: str

@app.get("/")
def read_root():
    return {"message": "Welcome to the VividReel API!"}


@app.post("/upload/")
async def create_upload_videos(
    # --- UPDATED: Accept both mood and event_type ---
    mood: Mood = Form(...), 
    event_type: EventType = Form(...),
    files: List[UploadFile] = File(...)
):
    
    session_id = str(uuid.uuid4())
    session_path = os.path.join(UPLOAD_DIR, session_id)
    os.makedirs(session_path, exist_ok=True)
    
    try:
        # Save mood.txt
        with open(os.path.join(session_path, "mood.txt"), "w") as f:
            f.write(mood.value)
        # --- NEW: Save event_type.txt ---
        with open(os.path.join(session_path, "event_type.txt"), "w") as f:
            f.write(event_type.value)
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save mood or event_type: {e}")
        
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
        "message": f"Successfully uploaded {len(filenames)} files for mood: {mood.value}, event: {event_type.value}",
        "session_id": session_id,
        "filenames": filenames
    }


# --- /train endpoint is (correctly) REMOVED ---


@app.post("/process/")
async def process_videos(request: ProcessRequest):
    
    TARGET_DURATION_SECONDS = 420
    session_path = os.path.join(UPLOAD_DIR, request.session_id)
    scenes_path = os.path.join(session_path, "scenes")
    cascade_path = 'haarcascade_frontalface_default.xml' # Assumes this is in root

    if not os.path.isdir(session_path):
        raise HTTPException(status_code=404, detail="Session not found.")

    # --- Read mood.txt ---
    try:
        with open(os.path.join(session_path, "mood.txt"), "r") as f:
            mood = f.read().strip()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Mood file not found for this session.")
        
    # --- NEW: Read event_type.txt ---
    try:
        with open(os.path.join(session_path, "event_type.txt"), "r") as f:
            event_type = f.read().strip()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Event type file not found for this session.")
    
    print(f"Processing session {request.session_id} for mood: {mood}, event: {event_type}")
    try:
        # --- Core Processing Logic ---
        
        # Step 1: Split scenes
        all_scene_files = analysis.split_videos_into_scenes(session_path)
        if not all_scene_files:
             raise HTTPException(status_code=500, detail="No scenes found or created.")

        # Step 2: Predict scores (analysis.py loads the model)
        scene_scores = analysis.predict_scene_scores(all_scene_files)

        # Step 3: Sort scenes by predicted score
        sorted_scenes = sorted(scene_scores.items(), key=lambda item: item[1], reverse=True)

        # Step 4: Limit by duration
        good_scenes_to_check = [f for f, s in sorted_scenes if s > 0]
        scene_durations = analysis.get_scene_durations(good_scenes_to_check)
        
        final_scene_list_paths = []
        current_duration = 0
        
        for scene_file, score in sorted_scenes:
            if score <= 0:
                break
                
            duration = scene_durations.get(scene_file, 0)
            if duration > 0 and (current_duration + duration) <= TARGET_DURATION_SECONDS:
                final_scene_list_paths.append(scene_file)
                current_duration += duration
            elif current_duration >= TARGET_DURATION_SECONDS:
                break

        if not final_scene_list_paths:
             raise HTTPException(status_code=404, detail="No scenes fit within the target duration based on model scores.")
        print(f"Selected {len(final_scene_list_paths)} scenes totaling {current_duration:.2f} seconds based on model prediction.")

        # Step 5: Assemble final video
        final_filename = analysis.create_final_video(
            session_path,
            final_scene_list_paths,
            mood,
            event_type # --- NEW: Pass event_type ---
        )
        
        # Step 6: Create download URL
        download_url = f"/download/{request.session_id}/{final_filename}"
        final_filenames_used = [os.path.basename(f) for f in final_scene_list_paths]

        return {
            "message": "Processing complete using pre-trained model! Your video is ready.",
            "session_id": request.session_id,
            "mood": mood,
            "event_type": event_type, # --- NEW: Added to response ---
            "scenes_used_in_final": len(final_filenames_used),
            "final_video_duration_seconds": round(current_duration, 2),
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
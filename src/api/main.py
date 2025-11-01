# Path: src/api/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

# Import your route modules
from src.api.routes import health, process

app = FastAPI(title="VividReel API", version="1.0")

# Create outputs directory if it doesn't exist
Path("outputs").mkdir(parents=True, exist_ok=True)

# Mount the 'outputs' directory to serve static files (the final videos)
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allows all origins
    allow_credentials=True,
    allow_methods=["*"], # Allows all methods
    allow_headers=["*"], # Allows all headers
)

# Include your routers
app.include_router(health.router)
app.include_router(process.router)

@app.get("/")
def root():
    return {"message": "Welcome to the VividReel API. Go to /docs for a list of endpoints."}
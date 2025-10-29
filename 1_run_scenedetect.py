import os
import scenedetect
from scenedetect import SceneManager
from scenedetect.detectors import ContentDetector
from scenedetect.video_splitter import split_video_ffmpeg

# --- Configuration ---
RAW_VIDEO_DIR = 'raw_videos'
TEMP_SCENE_DIR = 'temp_scenes'
# Add any other video file extensions you use
VIDEO_EXTENSIONS = ('.mp4', '.mov', '.avi', '.mkv') 
# You can tweak this threshold. Lower = more scenes, Higher = fewer scenes.
SCENE_DETECTOR_THRESHOLD = 27.0 
# ---------------------

def find_videos(directory):
    """Finds all video files in the given directory."""
    video_files = []
    for f in os.listdir(directory):
        if f.lower().endswith(VIDEO_EXTENSIONS):
            video_files.append(os.path.join(directory, f))
    return video_files

def run_scene_detection():
    print(f"Starting scene detection...")
    print(f"Source folder: {RAW_VIDEO_DIR}")
    print(f"Output folder: {TEMP_SCENE_DIR}")

    # Ensure the output directory exists
    os.makedirs(TEMP_SCENE_DIR, exist_ok=True)
    
    video_paths = find_videos(RAW_VIDEO_DIR)
    
    if not video_paths:
        print(f"No video files found in {RAW_VIDEO_DIR}. Please add your videos.")
        return

    print(f"Found {len(video_paths)} videos to process.")

    for video_path in video_paths:
        video_name = os.path.basename(video_path)
        print(f"\n--- Processing: {video_name} ---")
        
        try:
            # 1. Open the video using the new API
            # This replaces VideoManager, start(), and set_downscale_factor()
            video = scenedetect.open_video(video_path)
            
            # 2. Setup scene manager
            scene_manager = SceneManager()
            scene_manager.add_detector(ContentDetector(threshold=SCENE_DETECTOR_THRESHOLD))
            
            # 3. Run the detection
            # This function now handles the video processing loop
            # and replaces the old scenedetect.detect_scenes()
            scene_manager.detect_scenes(video=video)
            
            # 4. Get the scene list
            scene_list = scene_manager.get_scene_list()
            
            if not scene_list:
                print(f"No scenes found in {video_name}. Skipping.")
                continue
                
            print(f"Found {len(scene_list)} scenes. Splitting video...")
            
            # 5. Split the video (This function is the same)
            video_name_base = os.path.splitext(video_name)[0]
            output_template = os.path.join(TEMP_SCENE_DIR, f"{video_name_base}-Scene-$SCENE_NUMBER.mp4")

            split_video_ffmpeg(
                video_path,
                scene_list,
                output_file_template=output_template,
                show_progress=True
            )
            
            print(f"Finished splitting {video_name}.")
            
        except Exception as e:
            # We no longer need the 'finally' block to release the video,
            # as the new API handles it better.
            print(f"Error processing {video_name}: {e}")

    print("\n--- All videos processed. ---")
    print(f"All scenes are now in the '{TEMP_SCENE_DIR}' folder.")
    print("\nNext step: Manually label these clips!")

if __name__ == "__main__":
    run_scene_detection()
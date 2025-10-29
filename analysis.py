# import os
# import glob
# from scenedetect import open_video, SceneManager
# from scenedetect.detectors import ContentDetector
# from scenedetect.video_splitter import split_video_ffmpeg
# import cv2
# import numpy as np

# # Correct imports for moviepy 2.x
# from moviepy import (
#     VideoFileClip,
#     concatenate_videoclips,
#     AudioFileClip,
#     vfx,afx
# )


# def split_videos_into_scenes(session_path: str) -> list:
#     print(f"Starting scene detection for session: {session_path}")

#     scenes_path = os.path.join(session_path, "scenes")
#     os.makedirs(scenes_path, exist_ok=True)

#     video_extensions = ["*.mp4", "*.mov", "*.avi", "*.mkv"]
#     video_files = []
#     for ext in video_extensions:
#         video_files.extend(glob.glob(os.path.join(session_path, ext)))

#     if not video_files:
#         print("No video files found to process.")
#         return []

#     for video_file in video_files:
#         video = None
#         try:
#             print(f"Processing file: {video_file}")
#             video = open_video(video_file)

#             scene_manager = SceneManager()
#             scene_manager.add_detector(ContentDetector())

#             scene_manager.detect_scenes(video)
#             scene_list = scene_manager.get_scene_list()

#             if not scene_list:
#                 print(f"No scenes detected in {video_file}.")
#                 continue

#             print(f"Detected {len(scene_list)} scenes in {video_file}.")

#             split_video_ffmpeg(
#                 video_file,
#                 scene_list,
#                 output_file_template=f"{scenes_path}/$VIDEO_NAME-scene-$SCENE_NUMBER.mp4",
#                 show_progress=False
#             )

#         except Exception as e:
#             print(f"Error processing file {video_file}: {e}")


#         finally:
#             if video:
#                 del video

#     all_scene_files = glob.glob(os.path.join(scenes_path, "*.mp4"))
#     print(f"Total scenes created: {len(all_scene_files)}")
#     return all_scene_files


# def _calculate_focus_score(frame) -> float:
#     if frame is None:
#         return 0
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     return cv2.Laplacian(gray, cv2.CV_64F).var()


# def _calculate_motion_score(frame1, frame2) -> float:
#     if frame1 is None or frame2 is None:
#         return 0

#     gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
#     gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
#     diff = cv2.absdiff(gray1, gray2)

#     _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

#     motion_pct = np.mean(thresh)
#     return motion_pct

# def select_best_scenes(scene_files: list) -> list:
#     """
#     Analyzes scene files for focus, motion, and faces.
#     Filters out low-quality scenes and returns a list of
#     (score, filepath) tuples, sorted by score (highest first).
#     """
#     FOCUS_THRESHOLD = 75.0
#     MOTION_THRESHOLD = 1.0
#     FACE_BONUS = 50.0  # How much bonus score each detected face adds

#     # --- Load Face Detector ---
#     # Ensure 'haarcascade_frontalface_default.xml' is in your project folder
#     cascade_path = 'haarcascade_frontalface_default.xml'
#     if not os.path.exists(cascade_path):
#         raise FileNotFoundError(f"Face detection model not found: {cascade_path}. Download it from OpenCV's GitHub.")
#     face_cascade = cv2.CascadeClassifier(cascade_path)
#     # --- End Face Detector Load ---

#     scored_scenes = [] # Store tuples (score, filepath)
#     print(f"Analyzing {len(scene_files)} scenes for quality and faces...")

#     for scene_file in scene_files:
#         cap = None
#         try:
#             cap = cv2.VideoCapture(scene_file)
#             if not cap.isOpened():
#                 print(f"Warning: Could not open scene file: {scene_file}")
#                 continue

#             # Read frames needed for analysis
#             ret, first_frame = cap.read()
#             if not ret: continue

#             total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#             if total_frames < 2: continue # Need at least 2 frames

#             middle_frame_index = total_frames // 2
#             cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame_index)
#             ret, middle_frame = cap.read()
#             if not ret: continue

#             # For motion, use frame before the last one if possible
#             last_frame_index = max(0, total_frames - 2) # Avoid reading very last frame if buggy
#             cap.set(cv2.CAP_PROP_POS_FRAMES, last_frame_index)
#             ret, last_frame = cap.read()
#             if not ret: continue # Use first_frame if last_frame fails? Or skip?

#             # --- Calculate Scores ---
#             focus_score = _calculate_focus_score(middle_frame)
#             motion_score = _calculate_motion_score(first_frame, last_frame)

#             # --- Face Detection ---
#             num_faces = 0
#             if middle_frame is not None:
#                 gray_middle = cv2.cvtColor(middle_frame, cv2.COLOR_BGR2GRAY)
#                 # Adjust scaleFactor and minNeighbors for sensitivity/speed
#                 faces = face_cascade.detectMultiScale(
#                     gray_middle,
#                     scaleFactor=1.1,
#                     minNeighbors=5,
#                     minSize=(30, 30) # Ignore very small detections
#                 )
#                 num_faces = len(faces)
#             # --- End Face Detection ---

#             # --- Filter based on minimum quality ---
#             if focus_score < FOCUS_THRESHOLD or motion_score < MOTION_THRESHOLD:
#                 # print(f"REJECTED {os.path.basename(scene_file)}: Low Quality (Focus={focus_score:.1f}, Motion={motion_score:.1f})")
#                 continue # Skip scoring if below threshold

#             # --- Calculate Priority Score ---
#             # Base score for passing quality checks + bonus for faces
#             priority_score = 100 + (num_faces * FACE_BONUS)
#             # Optional: Add small bonus based on focus/motion magnitude?
#             # priority_score += (focus_score / 100) + motion_score

#             scored_scenes.append((priority_score, scene_file))
#             # print(f"KEPT {os.path.basename(scene_file)}: Score={priority_score:.1f} (Faces={num_faces}, Focus={focus_score:.1f}, Motion={motion_score:.1f})")


#         except Exception as e:
#             print(f"Error analyzing scene {scene_file}: {e}")

#         finally:
#             if cap:
#                 cap.release()

#     # --- Sort scenes by score (highest score first) ---
#     scored_scenes.sort(key=lambda item: item[0], reverse=True)

#     print(f"Analysis complete: Prioritized {len(scored_scenes)} scenes.")

#     # Return only the file paths, now sorted by priority
#     sorted_scene_files = [filepath for score, filepath in scored_scenes]
#     return sorted_scene_files

# # --- End of replaced function ---


# # ... (Keep MUSIC_DIR, MUSIC_MAP, filter functions, FILTER_MAP, create_final_video, get_scene_durations) ...

# MUSIC_DIR = "music"

# MUSIC_MAP = {
#     "birthday": "happy-uplifting.mp3",
#     "wedding": "romantic-wedding.mp3",
#     "travel": "inspiring-travel.mp3",
#     "default": "default-music.mp3"
# }

# def apply_vibrant_filter(clip):
#     return vfx.colorx(clip, 1.05) 

# def apply_warm_filter(clip):
#     effect = vfx.LumContrast(lum=0, contrast=1, contrast_threshold=128)
#     return clip.with_effects([effect])

# FILTER_MAP = {
#     "travel": apply_vibrant_filter,
#     "birthday": apply_warm_filter,
#     "wedding": apply_warm_filter,
#     "default": None
# }


# def create_final_video(
#     session_path: str,
#     best_scene_files: list,
#     event_type: str
# ) -> str:

#     print(f"Assembling final video for event: {event_type}")

#     event_key = event_type.lower()
#     filter_to_apply = FILTER_MAP.get(event_key, FILTER_MAP["default"])

#     music_file = MUSIC_MAP.get(event_key, MUSIC_MAP["default"])
#     music_path = os.path.join(MUSIC_DIR, music_file)
#     if not os.path.exists(music_path):
#         print(f"Warning: Music file not found: {music_path}. Using default.")
#         music_file = MUSIC_MAP["default"]
#         music_path = os.path.join(MUSIC_DIR, music_file)
#         if not os.path.exists(music_path):
#              raise FileNotFoundError(f"Default music file not found! Please add '{music_file}' to the 'music' folder.")


#     processed_clips = []
#     CROSSFADE_DURATION = 0.5

#     for file_path in best_scene_files:
#         clip = None
#         try:
#             clip = VideoFileClip(file_path)

#             # Apply FadeIn
#             fade_in_effect = vfx.FadeIn(CROSSFADE_DURATION)
#             clip = clip.with_effects([fade_in_effect])
#             # Apply FadeOut
#             fade_out_effect = vfx.FadeOut(CROSSFADE_DURATION)
#             clip = clip.with_effects([fade_out_effect])

#             if filter_to_apply:
#                 clip = filter_to_apply(clip)

#             clip = clip.without_audio()
#             processed_clips.append(clip)

#         except Exception as e:
#             print(f"Error processing clip {file_path}: {e}")
#             if clip:
#                 clip.close()

#     if not processed_clips:
#         raise ValueError("No clips were successfully processed.")

#     final_video = concatenate_videoclips(
#         processed_clips,
#         padding=-CROSSFADE_DURATION,
#         method="compose"
#     )

#     audio_clip = None
#     try:
#         audio_clip = AudioFileClip(music_path)

#         if final_video.duration > audio_clip.duration:
#              loop_effect = afx.AudioLoop(duration=final_video.duration)
#              audio_clip = audio_clip.with_effects([loop_effect])
#         else:
#             audio_clip = audio_clip.with_duration(final_video.duration)

#         fade_out_audio_effect = afx.AudioFadeOut(1.0)
#         audio_clip = audio_clip.with_effects([fade_out_audio_effect])

#         final_video = final_video.with_audio(audio_clip)
        

#     except Exception as e:
#         print(f"Error adding audio: {e}")

#     output_filename = "VividReel_Final.mp4"
#     output_path = os.path.join(session_path, output_filename)

#     print(f"Writing final video to: {output_path}")
#     final_video.write_videofile(
#         output_path,
#         codec="libx264",
#         audio_codec="aac",
#         temp_audiofile_path=session_path
#     )

#     print("Cleaning up resources...")
#     if audio_clip:
#         audio_clip.close()
#     final_video.close()
#     for clip in processed_clips:
#         clip.close()

#     print("Assembly complete.")
#     return output_filename

import os
import glob
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector
from scenedetect.video_splitter import split_video_ffmpeg
import cv2
import numpy as np
import joblib  # <-- NEW IMPORT
from deepface import DeepFace  # <-- NEW IMPORT

# Correct imports for moviepy 2.x
from moviepy import (
    VideoFileClip,
    concatenate_videoclips,
    AudioFileClip,
    vfx,afx
)

# --- MODEL CONFIGURATION ---
MODEL_PATH = 'models/vividreel_classifier.pkl'
SCALER_PATH = 'models/scaler.pkl'
HAAR_CASCADE_PATH = 'haarcascade_frontalface_default.xml'
# Minimum confidence model must have to include a clip
MIN_CONFIDENCE_THRESHOLD = 0.50 # (50%)
# ---------------------------

#
# --- THIS FUNCTION IS UNCHANGED ---
#
def split_videos_into_scenes(session_path: str) -> list:
    print(f"Starting scene detection for session: {session_path}")

    scenes_path = os.path.join(session_path, "scenes")
    os.makedirs(scenes_path, exist_ok=True)

    video_extensions = ["*.mp4", "*.mov", "*.avi", "*.mkv"]
    video_files = []
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(session_path, ext)))

    if not video_files:
        print("No video files found to process.")
        return []

    for video_file in video_files:
        video = None
        try:
            print(f"Processing file: {video_file}")
            video = open_video(video_file)

            scene_manager = SceneManager()
            scene_manager.add_detector(ContentDetector())

            scene_manager.detect_scenes(video)
            scene_list = scene_manager.get_scene_list()

            if not scene_list:
                print(f"No scenes detected in {video_file}.")
                continue

            print(f"Detected {len(scene_list)} scenes in {video_file}.")

            split_video_ffmpeg(
                video_file,
                scene_list,
                output_file_template=f"{scenes_path}/$VIDEO_NAME-scene-$SCENE_NUMBER.mp4",
                show_progress=False
            )

        except Exception as e:
            print(f"Error processing file {video_file}: {e}")
        finally:
            if video:
                del video

    all_scene_files = glob.glob(os.path.join(scenes_path, "*.mp4"))
    print(f"Total scenes created: {len(all_scene_files)}")
    return all_scene_files

#
# --- THESE FUNCTIONS ARE UNCHANGED ---
#
def _calculate_focus_score(frame) -> float:
    if frame is None:
        return 0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def _calculate_motion_score(frame1, frame2) -> float:
    if frame1 is None or frame2 is None:
        return 0

    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray1, gray2)

    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

    motion_pct = np.mean(thresh)
    return motion_pct

#
# --- NEW HELPER FUNCTION FOR EMOTIONS ---
#
def analyze_emotions_from_frame(frame):
    """
    Analyzes a single frame for emotions using DeepFace.
    Returns (True, 'emotion_name') or (False, 'none').
    """
    try:
        analysis = DeepFace.analyze(
            frame, 
            actions=['emotion'], 
            enforce_detection=True,
            detector_backend='opencv'
        )
        dominant_emotion = analysis[0]['dominant_emotion']
        return True, dominant_emotion
    except Exception as e:
        return False, 'none'

#
# --- !!! THIS IS THE UPDATED FUNCTION !!! ---
#
def select_best_scenes(scene_files: list) -> list:
    """
    Analyzes scenes using the TRAINED ML MODEL to select and score them.
    Returns a list of filepaths, sorted by the model's confidence score.
    """
    
    # --- 1. Load Model and Scaler ---
    print(f"Loading ML model from {MODEL_PATH}...")
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
        raise FileNotFoundError(f"Model ({MODEL_PATH}) or scaler ({SCALER_PATH}) not found. Please run 3_train_model.py.")
    
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    except Exception as e:
        raise Exception(f"Error loading model/scaler: {e}")

    # --- 2. Load Face Detector (for face COUNT) ---
    if not os.path.exists(HAAR_CASCADE_PATH):
        raise FileNotFoundError(f"Face detection model not found: {HAAR_CASCADE_PATH}.")
    face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)

    scored_scenes = [] # Store tuples (score, filepath)
    print(f"Analyzing {len(scene_files)} scenes with the ML model...")

    for scene_file in scene_files:
        cap = None
        try:
            cap = cv2.VideoCapture(scene_file)
            if not cap.isOpened():
                print(f"Warning: Could not open scene file: {scene_file}")
                continue

            # --- 3. Extract Frames (same as before) ---
            ret, first_frame = cap.read()
            if not ret: continue
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames < 2: continue
            middle_frame_index = total_frames // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame_index)
            ret, middle_frame = cap.read()
            if not ret: continue
            last_frame_index = max(0, total_frames - 2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, last_frame_index)
            ret, last_frame = cap.read()
            if not ret: continue

            # --- 4. Calculate ALL Features (for the model) ---
            focus_score = _calculate_focus_score(middle_frame)
            motion_score = _calculate_motion_score(first_frame, last_frame)
            
            gray_middle = cv2.cvtColor(middle_frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray_middle, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            num_faces = len(faces)
            
            has_emotion, dominant_emotion = analyze_emotions_from_frame(middle_frame)

            # --- 5. Build Feature Vector (MUST be in the same order as training!) ---
            features = [
                focus_score,
                motion_score,
                num_faces,
                1 if dominant_emotion == 'happy' else 0,
                1 if dominant_emotion == 'sad' else 0,
                1 if dominant_emotion == 'neutral' else 0,
                1 if dominant_emotion == 'angry' else 0,
                1 if dominant_emotion == 'fear' else 0,
                1 if dominant_emotion == 'disgust' else 0,
                1 if dominant_emotion == 'surprise' else 0,
                1 if dominant_emotion == 'none' else 0,
            ]
            
            # --- 6. Scale Features & Make Prediction ---
            scaled_features = scaler.transform([features]) # scaler expects a 2D array
            
            # Get the probability of it being a "Good Clip" (class 1)
            probability_score = model.predict_proba(scaled_features)[0][1]

            # --- 7. Store if it passes our confidence threshold ---
            if probability_score >= MIN_CONFIDENCE_THRESHOLD:
                scored_scenes.append((probability_score, scene_file))

        except Exception as e:
            print(f"Error analyzing scene {scene_file}: {e}")
        finally:
            if cap:
                cap.release()

    # --- 8. Sort scenes by model's confidence score (highest first) ---
    scored_scenes.sort(key=lambda item: item[0], reverse=True)

    print(f"Analysis complete: Model selected {len(scored_scenes)} scenes.")

    # Return only the file paths, now sorted by model priority
    sorted_scene_files = [filepath for score, filepath in scored_scenes]
    return sorted_scene_files

#
# --- ALL FUNCTIONS BELOW ARE UNCHANGED ---
#

MUSIC_DIR = "music"

MUSIC_MAP = {
    "birthday": "happy-uplifting.mp3",
    "wedding": "romantic-wedding.mp3",
    "travel": "inspiring-travel.mp3",
    "default": "default-music.mp3"
}

def apply_vibrant_filter(clip):
    return vfx.colorx(clip, 1.05) 

def apply_warm_filter(clip):
    effect = vfx.LumContrast(lum=0, contrast=1, contrast_threshold=128)
    return clip.with_effects([effect])

FILTER_MAP = {
    "travel": apply_vibrant_filter,
    "birthday": apply_warm_filter,
    "wedding": apply_warm_filter,
    "default": None
}


def create_final_video(
    session_path: str,
    best_scene_files: list,
    event_type: str
) -> str:

    print(f"Assembling final video for event: {event_type}")

    event_key = event_type.lower()
    filter_to_apply = FILTER_MAP.get(event_key, FILTER_MAP["default"])

    music_file = MUSIC_MAP.get(event_key, MUSIC_MAP["default"])
    music_path = os.path.join(MUSIC_DIR, music_file)
    if not os.path.exists(music_path):
        print(f"Warning: Music file not found: {music_path}. Using default.")
        music_file = MUSIC_MAP["default"]
        music_path = os.path.join(MUSIC_DIR, music_file)
        if not os.path.exists(music_path):
             raise FileNotFoundError(f"Default music file not found! Please add '{music_file}' to the 'music' folder.")


    processed_clips = []
    CROSSFADE_DURATION = 0.5

    for file_path in best_scene_files:
        clip = None
        try:
            clip = VideoFileClip(file_path)

            fade_in_effect = vfx.FadeIn(CROSSFADE_DURATION)
            clip = clip.with_effects([fade_in_effect])
            fade_out_effect = vfx.FadeOut(CROSSFADE_DURATION)
            clip = clip.with_effects([fade_out_effect])

            if filter_to_apply:
                clip = filter_to_apply(clip)

            clip = clip.without_audio()
            processed_clips.append(clip)

        except Exception as e:
            print(f"Error processing clip {file_path}: {e}")
            if clip:
                clip.close()

    if not processed_clips:
        raise ValueError("No clips were successfully processed.")

    final_video = concatenate_videoclips(
        processed_clips,
        padding=-CROSSFADE_DURATION,
        method="compose"
    )

    audio_clip = None
    try:
        audio_clip = AudioFileClip(music_path)

        if final_video.duration > audio_clip.duration:
             loop_effect = afx.AudioLoop(duration=final_video.duration)
             audio_clip = audio_clip.with_effects([loop_effect])
        else:
            audio_clip = audio_clip.with_duration(final_video.duration)

        fade_out_audio_effect = afx.AudioFadeOut(1.0)
        audio_clip = audio_clip.with_effects([fade_out_audio_effect])

        final_video = final_video.with_audio(audio_clip)
        

    except Exception as e:
        print(f"Error adding audio: {e}")

    output_filename = "VividReel_Final.mp4"
    output_path = os.path.join(session_path, output_filename)

    print(f"Writing final video to: {output_path}")
    final_video.write_videofile(
        output_path,
        codec="libx264",
        audio_codec="aac",
        temp_audiofile_path=session_path
    )

    print("Cleaning up resources...")
    if audio_clip:
        audio_clip.close()
    final_video.close()
    for clip in processed_clips:
        clip.close()

    print("Assembly complete.")
    return output_filename


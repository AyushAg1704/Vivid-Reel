import os
import cv2
import pandas as pd
from tqdm import tqdm
from deepface import DeepFace

# --- Import from your OWN analysis.py file ---
try:
    # We are re-using your exact functions for focus and motion
    from analysis import _calculate_focus_score, _calculate_motion_score
except ImportError:
    print("Error: Could not import from analysis.py.")
    print("Please make sure you saved your script as 'analysis.py' in this folder.")
    exit()

# --- Configuration ---
GOOD_CLIPS_DIR = 'labeled_clips/good_clips'
BAD_CLIPS_DIR = 'labeled_clips/bad_clips'
OUTPUT_CSV = 'data/training_data.csv'
HAAR_CASCADE_PATH = 'haarcascade_frontalface_default.xml' # For face COUNT
VIDEO_EXTENSIONS = ('.mp4', '.mov', '.avi', '.mkv')
# ---------------------

def analyze_emotions_from_frame(frame):
    """
    Analyzes a single frame for emotions using DeepFace.
    Returns (True, 'emotion_name') or (False, 'none').
    """
    try:
        # DeepFace analyzes the frame (numpy array) directly
        # We only care about the dominant emotion
        analysis = DeepFace.analyze(
            frame, 
            actions=['emotion'], 
            enforce_detection=True, # Enforce=True throws error if no face
            detector_backend='opencv' # Use opencv detector, it's fast
        )
        # DeepFace returns a list, even for one frame
        dominant_emotion = analysis[0]['dominant_emotion']
        return True, dominant_emotion
    except Exception as e:
        # This usually means no face was detected
        return False, 'none'

def process_directory(directory, label, face_cascade):
    """
    Processes all video clips in a given directory, extracts
    features, and assigns a label.
    """
    clip_data_list = []
    print(f"\nProcessing clips in '{directory}' with label: {label}")
    
    clip_files = [f for f in os.listdir(directory) if f.lower().endswith(VIDEO_EXTENSIONS)]
    
    if not clip_files:
        print(f"Warning: No video files found in {directory}.")
        return []

    # Use tqdm for a nice progress bar
    for clip_name in tqdm(clip_files, desc=f"Label {label} clips"):
        clip_path = os.path.join(directory, clip_name)
        cap = None
        
        try:
            # --- Frame Grabbing (from your analysis.py) ---
            cap = cv2.VideoCapture(clip_path)
            if not cap.isOpened():
                print(f"\nWarning: Could not open {clip_name}. Skipping.")
                continue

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
            # --- End Frame Grabbing ---

            # --- 1. Calculate Focus (Using YOUR function) ---
            focus_score = _calculate_focus_score(middle_frame)
            
            # --- 2. Calculate Motion (Using YOUR function) ---
            motion_score = _calculate_motion_score(first_frame, last_frame)

            # --- 3. Count Faces (Using logic from your script) ---
            gray_middle = cv2.cvtColor(middle_frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray_middle, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            num_faces = len(faces)

            # --- 4. Analyze Emotions (Using DeepFace) ---
            # We use the middle_frame again for emotion analysis
            has_emotion, dominant_emotion = analyze_emotions_from_frame(middle_frame)

            # --- 5. Store all features ---
            clip_data = {
                'clip_name': clip_name,
                'focus_score': focus_score,
                'motion_score': motion_score,
                'num_faces': num_faces,
                'emotion_happy': 1 if dominant_emotion == 'happy' else 0,
                'emotion_sad': 1 if dominant_emotion == 'sad' else 0,
                'emotion_neutral': 1 if dominant_emotion == 'neutral' else 0,
                'emotion_angry': 1 if dominant_emotion == 'angry' else 0,
                'emotion_fear': 1 if dominant_emotion == 'fear' else 0,
                'emotion_disgust': 1 if dominant_emotion == 'disgust' else 0,
                'emotion_surprise': 1 if dominant_emotion == 'surprise' else 0,
                'emotion_none': 1 if dominant_emotion == 'none' else 0,
                'label': label
            }
            
            clip_data_list.append(clip_data)

        except Exception as e:
            print(f"\nError processing {clip_path}: {e}. Skipping this file.")
        finally:
            if cap:
                cap.release()
            
    return clip_data_list

def main():
    print("--- Starting Dataset Creation ---")

    # 1. Load the Haar Cascade file (needed for face counting)
    if not os.path.exists(HAAR_CASCADE_PATH):
        print(f"Error: Could not find '{HAAR_CASCADE_PATH}'.")
        print("Please make sure it's in the main VividReel folder.")
        return
        
    face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    print("Face cascade model loaded.")

    # 2. Process both directories
    all_clip_data = []
    good_clips_data = process_directory(GOOD_CLIPS_DIR, 1, face_cascade)
    all_clip_data.extend(good_clips_data)
    
    bad_clips_data = process_directory(BAD_CLIPS_DIR, 0, face_cascade)
    all_clip_data.extend(bad_clips_data)

    # 3. Save to CSV
    if not all_clip_data:
        print("\nNo clips were processed. Is 'labeled_clips' empty? Exiting.")
        return

    print(f"\nProcessed a total of {len(all_clip_data)} clips.")
    
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df = pd.DataFrame(all_clip_data)
    df = df.fillna(0) # Just in case any NaN values slipped in
    
    df.to_csv(OUTPUT_CSV, index=False)
    
    print(f"\n--- Success! ---")
    print(f"Dataset saved to '{OUTPUT_CSV}'.")
    print("\nNext step: Run '3_train_model.py'")

if __name__ == "__main__":
    main()
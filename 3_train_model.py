import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler

# --- Configuration ---
DATA_PATH = 'data/training_data.csv'
MODEL_PATH = 'models/vividreel_classifier.pkl'

# Define the columns your model will learn from
# MUST match the columns from 2_create_dataset.py
FEATURE_COLUMNS = [
    'focus_score', 'motion_score', 'num_faces',
    'emotion_happy', 'emotion_sad', 'emotion_neutral', 'emotion_angry', 
    'emotion_fear', 'emotion_disgust', 'emotion_surprise', 'emotion_none'
]

# Define what you are trying to predict
TARGET_COLUMN = 'label'
# ---------------------

def main():
    print("--- Starting Model Training ---")

    # --- 1. Load Data ---
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data file not found at {DATA_PATH}")
        print("Please run '2_create_dataset.py' first.")
        return
        
    print(f"Loading dataset from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    
    # Simple data cleaning: drop any rows that have missing values
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    
    if df.empty:
        print("Error: No data to train on. The CSV might be empty or all rows had errors.")
        return

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    print(f"Dataset loaded: {len(X)} total clips.")
    
    if len(df[TARGET_COLUMN].unique()) < 2:
        print(f"Error: The dataset has only one class (e.g., all '0's or all '1's).")
        print("Please check your labeled_clips folders and re-run step 2.")
        return

    # --- 2. Split Data ---
    print("Splitting data into training (80%) and testing (20%) sets...")
    
    # stratify=y ensures that your train and test sets have the
    # same proportion of 0s and 1s as your full dataset.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42, # Ensures you get the same split every time
        stratify=y
    )
    
    print(f"Training set: {len(X_train)} clips")
    print(f"Testing set: {len(X_test)} clips")

    # --- 3. Feature Scaling (Optional but good practice) ---
    # Scales data (e.g., focus_score from 0-1000) to be on a similar
    # range as other features (e.g., num_faces from 0-5).
    # This helps many models train better.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # IMPORTANT: We must also save this scaler to use it later!
    scaler_path = os.path.join(os.path.dirname(MODEL_PATH), 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"Feature scaler saved to {scaler_path}")


    # --- 4. Train Model ---
    print("\nTraining RandomForestClassifier...")
    # n_estimators=100 is a good default
    # random_state=42 ensures the model is reproducible
    # n_jobs=-1 uses all available CPU cores to speed up training
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    
    model.fit(X_train, y_train)
    
    print("Training complete.")

    # --- 5. Evaluate Model ---
    print("\n--- Model Evaluation (on Test Set) ---")
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"Overall Accuracy: {acc * 100:.2f}%")
    
    print("\nClassification Report:")
    # This report is key:
    # 'precision' = Of the clips the model *called* 'Good', how many were *really* 'Good'?
    # 'recall' = Of all the *real* 'Good' clips, how many did the model *find*?
    print(classification_report(y_test, y_pred, target_names=['Bad Clip (0)', 'Good Clip (1)']))

    # --- 6. Show Feature Importance ---
    print("\n--- Feature Importance ---")
    # This shows which features the model found most useful
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
    print(importances.sort_values(ascending=False))

    # --- 7. Save Model ---
    print(f"\nSaving model to {MODEL_PATH}...")
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    
    print("\n--- Success! ---")
    print(f"Model saved to '{MODEL_PATH}'.")
    print("\nNext step: Modify 'analysis.py' or 'main.py' to use this new model!")

if __name__ == "__main__":
    main()
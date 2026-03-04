import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import json
import numpy as np
import math
import time

# ==========================================
# System Configuration
# ==========================================
IMG_FOLDER = "dis_img"
DATA_FILE = "gestures_data.json"
CRITICAL_THRESHOLD = 0.3 # THIS ONE CAN BE TUNED BASED ON YOUR TESTING (Lower = Stricter Matching)
MODEL_PATH = "hand_landmarker.task" # Model file for Tasks API

print(f"MediaPipe version: {mp.__version__}")
print(f"NumPy version: {np.__version__}")
print(f"OpenCV version: {cv2.__version__}")

# Create folder automatically if it doesn't exist
os.makedirs(IMG_FOLDER, exist_ok=True)

# Define Hand Connections manually
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                                # Palm base
]

def draw_landmarks_cv2(image, hand_landmarks):
    """Draws hand landmarks and connections using pure OpenCV"""
    h, w, c = image.shape
    pixel_landmarks = []
    
    # Convert normalized coordinates to pixel coordinates
    for lm in hand_landmarks:
        px, py = int(lm.x * w), int(lm.y * h)
        pixel_landmarks.append((px, py))
        
    # Draw connections (lines)
    for connection in HAND_CONNECTIONS:
        start_idx, end_idx = connection
        cv2.line(image, pixel_landmarks[start_idx], pixel_landmarks[end_idx], (0, 255, 0), 2)
        
    # Draw landmarks (circles)
    for px, py in pixel_landmarks:
        cv2.circle(image, (px, py), 4, (0, 0, 255), -1)

# Mathematical function: Normalize hand landmarks (Updated for Tasks API structure)
def normalize_hand(hand_landmarks):
    wrist_x = hand_landmarks[0].x
    wrist_y = hand_landmarks[0].y
    mcp_x = hand_landmarks[9].x
    mcp_y = hand_landmarks[9].y
    scale = math.hypot(mcp_x - wrist_x, mcp_y - wrist_y)
    if scale < 1e-6: scale = 1e-6 
    
    normalized_points = []
    for lm in hand_landmarks:
        nx = (lm.x - wrist_x) / scale
        ny = (lm.y - wrist_y) / scale
        normalized_points.append([nx, ny])
    return normalized_points

# Mathematical function: Calculate distance between two normalized hands
def calculate_hand_distance(live_hand, template_hand):
    total_error = 0
    for p1, p2 in zip(live_hand, template_hand):
        dist = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        total_error += dist
    return total_error / 21.0 

# ==========================================
# Initialization & Auto-Cleanup
# ==========================================
saved_data = {}
if os.path.exists(DATA_FILE):
    with open(DATA_FILE, 'r') as f:
        saved_data = json.load(f)

# Initialize MediaPipe Tasks API
if not os.path.exists(MODEL_PATH):
    print(f"ERROR: Model file '{MODEL_PATH}' not found!")
    exit(1)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=4,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

# Camera Initialization
cap = cv2.VideoCapture(0)

# Load meme images into memory
def load_memes():
    memes = {}
    meme_files = [f for f in os.listdir(IMG_FOLDER) if f.endswith(('.jpg', '.png', '.jpeg', '.webp', '.jfif'))]
    for meme_name in meme_files:
        img_path = os.path.join(IMG_FOLDER, meme_name)
        img = cv2.imread(img_path)
        if img is not None:
            memes[meme_name] = cv2.resize(img, (640, 480))
    return memes

loaded_memes = load_memes()
meme_filenames = list(loaded_memes.keys())
black_screen = np.zeros((480, 640, 3), dtype=np.uint8)

# AUTO-CLEANUP SYSTEM (Handle deleted images)
orphaned_keys = [k for k in saved_data.keys() if k not in meme_filenames]
if orphaned_keys:
    print(f"พบข้อมูลตกค้าง {len(orphaned_keys)} รายการ (รูปภาพถูกลบไปแล้ว)")
    for k in orphaned_keys:
        del saved_data[k]
        print(f"ลบข้อมูลท่าทางของ: {k}")
    # Update JSON file after cleanup
    with open(DATA_FILE, 'w') as f:
        json.dump(saved_data, f)
# -----------------------------------------------------

# Program State: "PLAY" or "RECORD"
current_mode = "PLAY"
record_index = 0

print("Starting in PLAY MODE")

while True:
    ret, frame = cap.read()
    if not ret: 
        print("Error: Could not read frame from camera.")
        break
        
    img = cv2.flip(frame, 1)
    img = cv2.resize(img, (640, 480))
    image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Process Hands using Tasks API
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    detection_result = detector.detect(mp_image)
    
    live_norm_hands = []
    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            draw_landmarks_cv2(img, hand_landmarks)
            live_norm_hands.append(normalize_hand(hand_landmarks))

    key = cv2.waitKey(1) & 0xFF

    # ==========================================
    # PLAY MODE
    # ==========================================
    if current_mode == "PLAY":
        configured_count = sum(1 for m in meme_filenames if m in saved_data)
        unconfigured_count = len(meme_filenames) - configured_count
        
        cv2.putText(img, f"Configured: {configured_count}/{len(meme_filenames)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, f"Unconfigured: {unconfigured_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(img, "Press 'O' to enter RECORD MODE", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(img, "Press 'Q' to quit", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        best_match_name = None
        best_match_error = float('inf')

        for meme_name, template_hands in saved_data.items():
            req_hands = len(template_hands)
            if len(live_norm_hands) < req_hands or req_hands == 0:
                continue
                
            total_gesture_error = 0
            used_live_indices = set()
            
            for temp_hand in template_hands:
                min_hand_err = float('inf')
                best_live_idx = -1
                
                for i, live_hand in enumerate(live_norm_hands):
                    if i in used_live_indices: continue
                    err = calculate_hand_distance(live_hand, temp_hand)
                    if err < min_hand_err:
                        min_hand_err = err
                        best_live_idx = i
                
                total_gesture_error += min_hand_err
                if best_live_idx != -1:
                    used_live_indices.add(best_live_idx)
                    
            avg_gesture_error = total_gesture_error / req_hands
            
            if avg_gesture_error < CRITICAL_THRESHOLD and avg_gesture_error < best_match_error:
                best_match_error = avg_gesture_error
                best_match_name = meme_name

        right_panel = black_screen.copy() 
        if best_match_name and best_match_name in loaded_memes:
            right_panel = loaded_memes[best_match_name]
            cv2.putText(img, f"Matched: {best_match_name}", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(img, f"Error: {best_match_error:.2f}", (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        combined_screen = np.hstack((img, right_panel))
        cv2.imshow("Meme Gesture Controller", combined_screen)

        if key == ord('o') or key == ord('O'):
            current_mode = "RECORD"
            record_index = 0
            print("\n--- Entering RECORD MODE ---")

    # ==========================================
    # RECORD MODE
    # ==========================================
    elif current_mode == "RECORD":
        if record_index >= len(meme_filenames):
            print("All images processed. Returning to PLAY mode.")
            with open(DATA_FILE, 'w') as f:
                json.dump(saved_data, f)
            current_mode = "PLAY"
            continue
            
        current_meme = meme_filenames[record_index]
        has_old_data = current_meme in saved_data
        
        cv2.putText(img, f"Mimic: {current_meme}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(img, "SPACE = Record", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(img, "'S' = Skip this image", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(img, "'A' = Skip ALL configured", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(img, "'O' = Back to PLAY mode", (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        if has_old_data:
            cv2.putText(img, "[Has old data recorded]", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        right_panel = loaded_memes[current_meme]
        combined_screen = np.hstack((img, right_panel))
        cv2.imshow("Meme Gesture Controller", combined_screen)

        if key == ord(' '):
            if len(live_norm_hands) > 0:
                print(f"Saved gesture for {current_meme} ({len(live_norm_hands)} hands)")
                saved_data[current_meme] = live_norm_hands 
                record_index += 1
                time.sleep(0.5) 
            else:
                print("No hands detected! Please show hands clearly.")
                
        elif key == ord('s') or key == ord('S'):
            print(f"Skipped {current_meme}")
            record_index += 1
            
        elif key == ord('a') or key == ord('A'):
            print("Skipping all configured images...")
            while record_index < len(meme_filenames) and meme_filenames[record_index] in saved_data:
                record_index += 1
                
        elif key == ord('o') or key == ord('O'):
            print("Exiting SETUP, returning to PLAY mode.")
            with open(DATA_FILE, 'w') as f:
                json.dump(saved_data, f)
            current_mode = "PLAY"

    if key == ord('q') or key == ord('Q'):
        break

with open(DATA_FILE, 'w') as f:
    json.dump(saved_data, f)
    
cap.release()
cv2.destroyAllWindows()
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dados")
MODEL_DIR = os.path.join(BASE_DIR, "modelos")

CAMERA_ID = 0
MIN_CONFIDENCE = 0.6

# Mediapipe pose config
POSE_COMPLEXITY = 0
POSE_DETECTION_CONFIDENCE = 0.5
POSE_TRACKING_CONFIDENCE = 0.5

NUM_LANDMARKS = 33
FEATURES_PER_LANDMARK = 4  # x, y, z, visibility
TOTAL_FEATURES = NUM_LANDMARKS * FEATURES_PER_LANDMARK

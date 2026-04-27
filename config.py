"""
config.py — Central configuration for TeacherBot Behavior Engine.
Loads settings from environment variables / .env file.
"""

import os
from dotenv import load_dotenv

# Load .env file from the project root (parent of this file's directory)
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

# ──────────────────────────────────────────────────────────────────────────────
# Ollama settings
# ──────────────────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "gemma4:4b")

# ──────────────────────────────────────────────────────────────────────────────
# Allowed output values (used for validation)
# ──────────────────────────────────────────────────────────────────────────────
ALLOWED_TEACHER_BEHAVIORS = {
    "give_floor",
    "check_understanding",
    "explain_again",
    "encourage",
    "continue_lesson",
    "regain_attention",
    "wait_observe",
}

ALLOWED_ROBOT_ACTIONS = {
    "face_student",
    "point_to_student",
    "nod",
    "explain_slowly",
    "wait",
    "scan_classroom",
}

ALLOWED_TARGET_ZONES = {"center", "left", "right", "unknown"}

ALLOWED_PRIORITIES = {1, 2, 3}

# ──────────────────────────────────────────────────────────────────────────────
# Default paths
# ──────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(__file__)
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
RAW_DATASET_PATH = os.path.join(DATASET_DIR, "raw_visual_dataset.json")
TRAINING_DATASET_PATH = os.path.join(DATASET_DIR, "behavior_training_dataset.jsonl")
TEST_SCENES_PATH = os.path.join(DATASET_DIR, "test_scenes.json")

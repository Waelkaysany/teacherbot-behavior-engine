"""
src/dataset_builder.py — Converts raw visual JSON into JSONL training data.
"""

import json
import logging
import os
from typing import Optional

from src.json_utils import load_json_file, append_jsonl_line

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Labeling helpers
# ──────────────────────────────────────────────────────────────────────────────

def _infer_teacher_behavior(scene: dict) -> str:
    """
    Infer the teacher_behavior label from a scene using priority_actions
    and visual detections (in that order of precedence).
    """
    priority_actions = scene.get("priority_actions", [])
    visual = scene.get("visual", {})
    detections = visual.get("detections", [])
    summary = scene.get("classroom_summary", {})

    # 1. Prefer the first priority_action
    if priority_actions:
        action = priority_actions[0].get("action", "")
        if action == "give_floor":
            return "give_floor"
        if action == "check_understanding":
            return "check_understanding"

    # 2. Summary-level urgent signals (hand raised / confused / no persons)
    if summary.get("hand_raised_count", 0) > 0:
        return "give_floor"
    if summary.get("confused_count", 0) > 0:
        return "check_understanding"
    if summary.get("total_persons", 0) == 0:
        return "wait_observe"

    # 3. Low attention / disorder takes priority over attentive detection
    if summary.get("attention_score", 1.0) < 0.3 or summary.get("order_status") == "needs_intervention":
        return "regain_attention"

    # 4. Fall back to visual detection behavior
    if detections:
        behavior = detections[0].get("behavior", "")
        if behavior == "hand_raised":
            return "give_floor"
        if behavior == "confused":
            return "check_understanding"
        if behavior == "attentive":
            return "continue_lesson"

    # 5. Attentive count signal
    if summary.get("attentive_count", 0) > 0 and summary.get("attention_score", 0.0) >= 0.6:
        return "continue_lesson"

    return "continue_lesson"


def _infer_robot_action(teacher_behavior: str) -> str:
    mapping = {
        "give_floor": "face_student",
        "check_understanding": "explain_slowly",
        "explain_again": "explain_slowly",
        "encourage": "nod",
        "continue_lesson": "nod",
        "regain_attention": "face_student",
        "wait_observe": "scan_classroom",
    }
    return mapping.get(teacher_behavior, "wait")


def _infer_speech(teacher_behavior: str, priority_actions: list) -> tuple[str, str]:
    """Return (speech_darija, speech_english) for a given behavior."""
    # If priority action has Darija speech, prefer it
    if priority_actions and priority_actions[0].get("speech_darija"):
        darija = priority_actions[0]["speech_darija"]
    else:
        speech_map_darija = {
            "give_floor": "تفضل، شنو هو السؤال ديالك؟",
            "check_understanding": "واش فهمتي؟ نقدر نشرحها بطريقة أبسط.",
            "explain_again": "خليني نشرح هاد النقطة مرة أخرى بطريقة أوضح.",
            "encourage": "مزيان، كمل هكا، نتا على الطريق الصحيح.",
            "continue_lesson": "مزيان، نكملو الدرس.",
            "regain_attention": "ركزو معايا شوية، هاد النقطة مهمة.",
            "wait_observe": "غادي ننتظر حتى يرجعو المتعلمين.",
        }
        darija = speech_map_darija.get(teacher_behavior, "")

    speech_map_english = {
        "give_floor": "Go ahead, what is your question?",
        "check_understanding": "Did you understand? I can explain it in a simpler way.",
        "explain_again": "Let me explain this point again more clearly.",
        "encourage": "Great, keep going, you're on the right track.",
        "continue_lesson": "Great, let's continue the lesson.",
        "regain_attention": "Pay attention with me for a moment, this point is important.",
        "wait_observe": "I will wait until the students return.",
    }
    english = speech_map_english.get(teacher_behavior, "")

    return darija, english


def _infer_priority(teacher_behavior: str) -> int:
    priority_map = {
        "give_floor": 2,
        "check_understanding": 1,
        "explain_again": 2,
        "encourage": 3,
        "continue_lesson": 3,
        "regain_attention": 1,
        "wait_observe": 3,
    }
    return priority_map.get(teacher_behavior, 3)


def _infer_target_zone(scene: dict) -> str:
    detections = scene.get("visual", {}).get("detections", [])
    if detections:
        return detections[0].get("zone", "unknown")
    priority_actions = scene.get("priority_actions", [])
    if priority_actions:
        return priority_actions[0].get("target", "unknown")
    return "unknown"


def _build_reason(teacher_behavior: str, scene: dict) -> str:
    summary = scene.get("classroom_summary", {})
    hand_raised = summary.get("hand_raised_count", 0)
    confused = summary.get("confused_count", 0)
    attentive = summary.get("attentive_count", 0)
    attn_score = summary.get("attention_score", 0.0)

    reasons = {
        "give_floor": f"Student raised hand (hand_raised_count={hand_raised}).",
        "check_understanding": f"Student appears confused (confused_count={confused}).",
        "explain_again": f"Student confused; re-explaining (confused_count={confused}).",
        "encourage": "Student is making progress; encouragement appropriate.",
        "continue_lesson": f"Class is attentive (attention_score={attn_score:.2f}, attentive_count={attentive}).",
        "regain_attention": f"Low attention (score={attn_score:.2f}) or class disorder detected.",
        "wait_observe": "No students detected; robot waits and scans.",
    }
    return reasons.get(teacher_behavior, "Rule-based label.")


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def label_scene(scene: dict) -> dict:
    """
    Given a single visual scene dict, produce a labelled output record
    suitable for JSONL training data.
    """
    priority_actions = scene.get("priority_actions", [])
    teacher_behavior = _infer_teacher_behavior(scene)
    robot_action = _infer_robot_action(teacher_behavior)
    speech_darija, speech_english = _infer_speech(teacher_behavior, priority_actions)
    priority = _infer_priority(teacher_behavior)
    target_zone = _infer_target_zone(scene)
    reason = _build_reason(teacher_behavior, scene)

    return {
        "teacher_behavior": teacher_behavior,
        "speech_darija": speech_darija,
        "speech_english": speech_english,
        "robot_action": robot_action,
        "target_zone": target_zone,
        "priority": priority,
        "reason": reason,
        "confidence": 0.90,  # Static confidence for rule-labelled data
    }


def build_dataset(input_path: str, output_path: str) -> int:
    """
    Read a raw visual dataset JSON file (list of scenes) and write a JSONL
    training dataset where each line is: { "input": {...}, "output": {...} }.

    Args:
        input_path:  Path to raw_visual_dataset.json (list of scene dicts).
        output_path: Path to write behavior_training_dataset.jsonl.

    Returns:
        Number of records written.
    """
    logger.info("Loading raw dataset from: %s", input_path)
    raw = load_json_file(input_path)

    # Support both a list of scenes or a dict with a "scenes" key
    if isinstance(raw, dict):
        scenes = raw.get("scenes", [])
    elif isinstance(raw, list):
        scenes = raw
    else:
        raise ValueError(f"Unexpected dataset format: {type(raw)}")

    # Truncate the output file if it already exists (safe for empty datasets)
    open(output_path, "w", encoding="utf-8").close()

    count = 0
    for scene in scenes:
        output_label = label_scene(scene)
        record = {
            "input": {"scene": scene},
            "output": output_label,
        }
        append_jsonl_line(output_path, record)
        count += 1

    logger.info("Dataset built: %d records → %s", count, output_path)
    return count

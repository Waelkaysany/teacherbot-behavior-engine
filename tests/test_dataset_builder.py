"""
tests/test_dataset_builder.py — Unit tests for dataset_builder.py
"""

import json
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.dataset_builder import label_scene, build_dataset


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

def make_scene(behavior: str, hand_raised: int = 0, confused: int = 0,
               attentive: int = 0, total_persons: int = 1,
               attention_score: float = 0.5, order_status: str = "normal",
               priority_action: str = None, zone: str = "center") -> dict:
    detections = []
    if total_persons > 0:
        detections.append({"zone": zone, "behavior": behavior, "confidence": 0.7})

    pa = []
    if priority_action:
        pa.append({"priority": 2, "action": priority_action, "speech_darija": "", "target": zone})

    return {
        "meta": {"frame_id": 1, "session_id": "TEST"},
        "visual": {"total_persons": total_persons, "detections": detections},
        "classroom_summary": {
            "hand_raised_count": hand_raised,
            "confused_count": confused,
            "attentive_count": attentive,
            "total_persons": total_persons,
            "attention_score": attention_score,
            "order_status": order_status,
        },
        "priority_actions": pa,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Tests: label_scene
# ──────────────────────────────────────────────────────────────────────────────

class TestLabelScene:

    def test_hand_raised_behavior_labels_give_floor(self):
        scene = make_scene("hand_raised", hand_raised=1)
        label = label_scene(scene)
        assert label["teacher_behavior"] == "give_floor"

    def test_confused_behavior_labels_check_understanding(self):
        scene = make_scene("confused", confused=1)
        label = label_scene(scene)
        assert label["teacher_behavior"] == "check_understanding"

    def test_attentive_behavior_labels_continue_lesson(self):
        scene = make_scene("attentive", attentive=3, attention_score=0.80)
        label = label_scene(scene)
        assert label["teacher_behavior"] == "continue_lesson"

    def test_empty_class_labels_wait_observe(self):
        scene = make_scene("", total_persons=0, attention_score=0.0, order_status="empty")
        label = label_scene(scene)
        assert label["teacher_behavior"] == "wait_observe"

    def test_low_attention_labels_regain_attention(self):
        scene = make_scene("attentive", attentive=1, attention_score=0.05, order_status="needs_intervention")
        label = label_scene(scene)
        assert label["teacher_behavior"] == "regain_attention"

    def test_priority_action_overrides_detection(self):
        # Detection says attentive but priority_action says give_floor
        scene = make_scene("attentive", attentive=2, attention_score=0.7,
                           priority_action="give_floor")
        label = label_scene(scene)
        assert label["teacher_behavior"] == "give_floor"

    def test_label_has_all_required_fields(self):
        scene = make_scene("hand_raised", hand_raised=1)
        label = label_scene(scene)
        required = [
            "teacher_behavior", "speech_darija", "speech_english",
            "robot_action", "target_zone", "priority", "reason", "confidence"
        ]
        for field in required:
            assert field in label, f"Missing field: {field}"

    def test_confidence_is_float(self):
        label = label_scene(make_scene("attentive", attentive=1, attention_score=0.7))
        assert isinstance(label["confidence"], float)
        assert 0.0 <= label["confidence"] <= 1.0

    def test_priority_is_integer(self):
        label = label_scene(make_scene("hand_raised", hand_raised=1))
        assert isinstance(label["priority"], int)
        assert label["priority"] in {1, 2, 3}

    def test_target_zone_from_detection(self):
        scene = make_scene("confused", confused=1, zone="left")
        label = label_scene(scene)
        assert label["target_zone"] == "left"


# ──────────────────────────────────────────────────────────────────────────────
# Tests: build_dataset
# ──────────────────────────────────────────────────────────────────────────────

class TestBuildDataset:

    def test_builds_jsonl_file(self):
        scenes = [
            make_scene("hand_raised", hand_raised=1),
            make_scene("confused", confused=1),
            make_scene("attentive", attentive=3, attention_score=0.80),
        ]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(scenes, f, ensure_ascii=False)
            input_path = f.name

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
            output_path = f.name

        try:
            count = build_dataset(input_path, output_path)
            assert count == 3

            with open(output_path, "r", encoding="utf-8") as f:
                lines = [l.strip() for l in f if l.strip()]
            assert len(lines) == 3

            for line in lines:
                record = json.loads(line)
                assert "input" in record
                assert "output" in record
                assert "scene" in record["input"]
                assert "teacher_behavior" in record["output"]
        finally:
            os.unlink(input_path)
            os.unlink(output_path)

    def test_empty_dataset_produces_zero_records(self):
        scenes = []

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(scenes, f)
            input_path = f.name

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
            output_path = f.name

        try:
            count = build_dataset(input_path, output_path)
            assert count == 0
        finally:
            os.unlink(input_path)
            if os.path.exists(output_path):
                os.unlink(output_path)

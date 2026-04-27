"""
tests/test_behavior_engine.py — Unit tests for behavior_engine.py
"""

import pytest
import sys
import os

# Ensure project root is on the path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.behavior_engine import rule_based_decision, TeacherBehaviorEngine
from src.json_utils import validate_behavior_response


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def hand_raised_scene():
    return {
        "meta": {"frame_id": 1, "session_id": "TEST"},
        "visual": {
            "total_persons": 1,
            "detections": [{"zone": "center", "behavior": "hand_raised", "confidence": 0.8}],
        },
        "classroom_summary": {
            "hand_raised_count": 1,
            "confused_count": 0,
            "attentive_count": 0,
            "total_persons": 1,
            "attention_score": 0.0,
            "order_status": "needs_intervention",
        },
        "priority_actions": [{"priority": 2, "action": "give_floor", "speech_darija": "تفضل", "target": "center"}],
    }


@pytest.fixture
def confused_scene():
    return {
        "meta": {"frame_id": 2, "session_id": "TEST"},
        "visual": {
            "total_persons": 2,
            "detections": [{"zone": "left", "behavior": "confused", "confidence": 0.75}],
        },
        "classroom_summary": {
            "hand_raised_count": 0,
            "confused_count": 1,
            "attentive_count": 0,
            "total_persons": 2,
            "attention_score": 0.3,
            "order_status": "normal",
        },
        "priority_actions": [],
    }


@pytest.fixture
def attentive_scene():
    return {
        "meta": {"frame_id": 3, "session_id": "TEST"},
        "visual": {
            "total_persons": 4,
            "detections": [{"zone": "center", "behavior": "attentive", "confidence": 0.9}],
        },
        "classroom_summary": {
            "hand_raised_count": 0,
            "confused_count": 0,
            "attentive_count": 4,
            "total_persons": 4,
            "attention_score": 0.85,
            "order_status": "normal",
        },
        "priority_actions": [],
    }


@pytest.fixture
def empty_scene():
    return {
        "meta": {"frame_id": 4, "session_id": "TEST"},
        "visual": {"total_persons": 0, "detections": []},
        "classroom_summary": {
            "hand_raised_count": 0,
            "confused_count": 0,
            "attentive_count": 0,
            "total_persons": 0,
            "attention_score": 0.0,
            "order_status": "empty",
        },
        "priority_actions": [],
    }


@pytest.fixture
def low_attention_scene():
    return {
        "meta": {"frame_id": 5, "session_id": "TEST"},
        "visual": {
            "total_persons": 3,
            "detections": [{"zone": "right", "behavior": "attentive", "confidence": 0.5}],
        },
        "classroom_summary": {
            "hand_raised_count": 0,
            "confused_count": 0,
            "attentive_count": 1,
            "total_persons": 3,
            "attention_score": 0.10,
            "order_status": "needs_intervention",
        },
        "priority_actions": [],
    }


# ──────────────────────────────────────────────────────────────────────────────
# Tests: rule_based_decision
# ──────────────────────────────────────────────────────────────────────────────

class TestRuleBasedDecision:

    def test_hand_raised_gives_give_floor(self, hand_raised_scene):
        result = rule_based_decision(hand_raised_scene)
        assert result["teacher_behavior"] == "give_floor"
        assert result["robot_action"] == "face_student"
        assert result["priority"] == 2

    def test_confused_gives_check_understanding(self, confused_scene):
        result = rule_based_decision(confused_scene)
        assert result["teacher_behavior"] == "check_understanding"
        assert result["robot_action"] == "explain_slowly"

    def test_attentive_gives_continue_lesson(self, attentive_scene):
        result = rule_based_decision(attentive_scene)
        assert result["teacher_behavior"] == "continue_lesson"
        assert result["robot_action"] == "nod"
        assert result["priority"] == 3

    def test_empty_class_gives_wait_observe(self, empty_scene):
        result = rule_based_decision(empty_scene)
        assert result["teacher_behavior"] == "wait_observe"
        assert result["robot_action"] == "scan_classroom"
        assert result["target_zone"] == "unknown"

    def test_low_attention_gives_regain_attention(self, low_attention_scene):
        result = rule_based_decision(low_attention_scene)
        assert result["teacher_behavior"] == "regain_attention"
        assert result["robot_action"] == "face_student"
        assert result["priority"] == 1

    def test_output_is_valid_schema(self, hand_raised_scene):
        result = rule_based_decision(hand_raised_scene)
        is_valid, errors = validate_behavior_response(result)
        assert is_valid, f"Schema validation failed: {errors}"

    def test_confidence_in_range(self, attentive_scene):
        result = rule_based_decision(attentive_scene)
        assert 0.0 <= result["confidence"] <= 1.0

    def test_darija_speech_not_empty(self, hand_raised_scene):
        result = rule_based_decision(hand_raised_scene)
        assert len(result["speech_darija"]) > 0

    def test_english_speech_not_empty(self, confused_scene):
        result = rule_based_decision(confused_scene)
        assert len(result["speech_english"]) > 0

    def test_priority_action_suggestion_respected(self):
        """If priority_actions says give_floor but no detection has hand_raised, still give_floor."""
        scene = {
            "meta": {"frame_id": 99},
            "visual": {
                "total_persons": 1,
                "detections": [{"zone": "right", "behavior": "attentive", "confidence": 0.6}],
            },
            "classroom_summary": {
                "hand_raised_count": 0,
                "confused_count": 0,
                "attentive_count": 1,
                "total_persons": 1,
                "attention_score": 0.75,
                "order_status": "normal",
            },
            "priority_actions": [
                {"priority": 2, "action": "give_floor", "speech_darija": "تفضل", "target": "right"}
            ],
        }
        result = rule_based_decision(scene)
        assert result["teacher_behavior"] == "give_floor"


# ──────────────────────────────────────────────────────────────────────────────
# Tests: JSON validation
# ──────────────────────────────────────────────────────────────────────────────

class TestValidation:

    def test_valid_response_passes(self):
        valid = {
            "teacher_behavior": "give_floor",
            "speech_darija": "تفضل",
            "speech_english": "Go ahead",
            "robot_action": "face_student",
            "target_zone": "center",
            "priority": 2,
            "reason": "Student raised hand",
            "confidence": 0.9,
        }
        is_valid, errors = validate_behavior_response(valid)
        assert is_valid, errors

    def test_missing_field_fails(self):
        invalid = {
            "teacher_behavior": "give_floor",
            # Missing most fields
        }
        is_valid, errors = validate_behavior_response(invalid)
        assert not is_valid
        assert any("Missing" in e for e in errors)

    def test_invalid_teacher_behavior_fails(self):
        data = {
            "teacher_behavior": "do_backflip",  # Not allowed
            "speech_darija": "...",
            "speech_english": "...",
            "robot_action": "nod",
            "target_zone": "center",
            "priority": 1,
            "reason": "test",
            "confidence": 0.5,
        }
        is_valid, errors = validate_behavior_response(data)
        assert not is_valid
        assert any("teacher_behavior" in e for e in errors)

    def test_confidence_out_of_range_fails(self):
        data = {
            "teacher_behavior": "give_floor",
            "speech_darija": "تفضل",
            "speech_english": "Go ahead",
            "robot_action": "face_student",
            "target_zone": "center",
            "priority": 2,
            "reason": "test",
            "confidence": 1.5,  # Out of range
        }
        is_valid, errors = validate_behavior_response(data)
        assert not is_valid

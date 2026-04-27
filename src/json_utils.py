"""
src/json_utils.py — JSON parsing, validation, and repair utilities.
"""

import json
import re
from typing import Any, Optional


def extract_json_object(text: str) -> Optional[str]:
    """
    Extract the first JSON object found in a string.
    Handles cases where the model wraps JSON in markdown code fences.
    """
    # Remove markdown fences like ```json ... ``` or ``` ... ```
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```", "", text)
    text = text.strip()

    # Find the first '{' and matching closing '}'
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    for i, ch in enumerate(text[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]

    return None


def parse_llm_response(response_text: str) -> Optional[dict]:
    """
    Try to parse raw LLM text into a Python dict.
    Returns None if parsing fails after repair attempts.
    """
    # First, try direct parse
    try:
        return json.loads(response_text.strip())
    except json.JSONDecodeError:
        pass

    # Attempt extraction
    extracted = extract_json_object(response_text)
    if extracted:
        try:
            return json.loads(extracted)
        except json.JSONDecodeError:
            pass

    return None


def validate_behavior_response(data: dict) -> tuple[bool, list[str]]:
    """
    Validate that an LLM behavior response contains all required fields
    and that values are within the allowed sets.

    Returns (is_valid, list_of_error_messages).
    """
    from config import (
        ALLOWED_TEACHER_BEHAVIORS,
        ALLOWED_ROBOT_ACTIONS,
        ALLOWED_TARGET_ZONES,
        ALLOWED_PRIORITIES,
    )

    errors: list[str] = []

    required_fields = [
        "teacher_behavior",
        "speech_darija",
        "speech_english",
        "robot_action",
        "target_zone",
        "priority",
        "reason",
        "confidence",
    ]

    for field in required_fields:
        if field not in data:
            errors.append(f"Missing required field: '{field}'")

    if "teacher_behavior" in data and data["teacher_behavior"] not in ALLOWED_TEACHER_BEHAVIORS:
        errors.append(
            f"Invalid teacher_behavior: '{data['teacher_behavior']}'. "
            f"Allowed: {ALLOWED_TEACHER_BEHAVIORS}"
        )

    if "robot_action" in data and data["robot_action"] not in ALLOWED_ROBOT_ACTIONS:
        errors.append(
            f"Invalid robot_action: '{data['robot_action']}'. "
            f"Allowed: {ALLOWED_ROBOT_ACTIONS}"
        )

    if "target_zone" in data and data["target_zone"] not in ALLOWED_TARGET_ZONES:
        errors.append(
            f"Invalid target_zone: '{data['target_zone']}'. "
            f"Allowed: {ALLOWED_TARGET_ZONES}"
        )

    if "priority" in data and data["priority"] not in ALLOWED_PRIORITIES:
        errors.append(
            f"Invalid priority: '{data['priority']}'. Allowed: {ALLOWED_PRIORITIES}"
        )

    if "confidence" in data:
        try:
            conf = float(data["confidence"])
            if not (0.0 <= conf <= 1.0):
                errors.append(f"Confidence must be between 0.0 and 1.0, got {conf}")
        except (TypeError, ValueError):
            errors.append(f"Confidence must be a float, got: {data['confidence']}")

    return len(errors) == 0, errors


def load_json_file(path: str) -> Any:
    """Load and parse a JSON file. Raises on error."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json_file(path: str, data: Any, indent: int = 2) -> None:
    """Save data as a JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def append_jsonl_line(path: str, record: dict) -> None:
    """Append a single JSON record as a line to a JSONL file."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

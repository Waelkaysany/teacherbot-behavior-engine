"""
src/evaluator.py — Evaluates TeacherBot decisions against expected behaviors.
"""

import logging
from typing import Optional

from src.behavior_engine import TeacherBehaviorEngine, rule_based_decision
from src.dataset_builder import label_scene
from src.json_utils import load_json_file

logger = logging.getLogger(__name__)


def evaluate_scenes(
    engine: Optional[TeacherBehaviorEngine],
    scenes: list[dict],
    use_rule_based: bool = False,
) -> dict:
    """
    Evaluate the behavior engine (or rule-based fallback) over a list of scenes.
    Compares the predicted teacher_behavior with the expected label.

    Args:
        engine:         A TeacherBehaviorEngine instance to test (or None for rule-based only).
        scenes:         List of visual scene dicts.
        use_rule_based: If True, evaluate rule_based_decision instead of the full engine.

    Returns:
        A dict with keys: total, correct, accuracy, results (list of per-scene dicts).
    """
    total = len(scenes)
    correct = 0
    results = []

    for idx, scene in enumerate(scenes, start=1):
        # Expected label
        expected = label_scene(scene)
        expected_behavior = expected["teacher_behavior"]

        # Predicted
        try:
            if use_rule_based or engine is None:
                predicted = rule_based_decision(scene)
            else:
                predicted = engine.decide(scene)
        except Exception as exc:
            logger.error("Error deciding scene %d: %s", idx, exc)
            predicted = {"teacher_behavior": "ERROR", "_source": "error"}

        predicted_behavior = predicted.get("teacher_behavior", "ERROR")
        match = predicted_behavior == expected_behavior

        if match:
            correct += 1

        meta = scene.get("meta", {})
        results.append(
            {
                "frame_id": meta.get("frame_id", idx),
                "session_id": meta.get("session_id", ""),
                "expected_behavior": expected_behavior,
                "predicted_behavior": predicted_behavior,
                "match": match,
                "source": predicted.get("_source", "llm"),
                "predicted_priority": predicted.get("priority"),
                "predicted_speech_darija": predicted.get("speech_darija", ""),
            }
        )

    accuracy = correct / total if total > 0 else 0.0

    return {
        "total": total,
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "results": results,
    }


def print_evaluation_report(report: dict) -> None:
    """Pretty-print an evaluation report to stdout."""
    print("\n" + "=" * 60)
    print(f"  TEACHERBOT EVALUATION REPORT")
    print("=" * 60)
    print(f"  Total scenes : {report['total']}")
    print(f"  Correct      : {report['correct']}")
    print(f"  Accuracy     : {report['accuracy'] * 100:.1f}%")
    print("=" * 60)
    print(f"  {'Frame':>6}  {'Expected':<22} {'Predicted':<22} {'Match':>5}")
    print("-" * 60)
    for r in report["results"]:
        match_str = "✓" if r["match"] else "✗"
        print(
            f"  {str(r.get('frame_id','?')):>6}  "
            f"{r['expected_behavior']:<22} "
            f"{r['predicted_behavior']:<22} "
            f"{match_str:>5}"
        )
    print("=" * 60 + "\n")

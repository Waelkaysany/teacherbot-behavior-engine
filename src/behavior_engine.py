"""
src/behavior_engine.py — Core TeacherBot decision engine.
Orchestrates prompt building, LLM calls, response repair, and rule-based fallback.
"""

import logging
from typing import Optional

from src.ollama_client import OllamaClient
from src.prompt_builder import build_behavior_prompt, build_strict_retry_prompt
from src.json_utils import parse_llm_response, validate_behavior_response

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Rule-based fallback (works without any LLM)
# ──────────────────────────────────────────────────────────────────────────────

def rule_based_decision(scene: dict) -> dict:
    """
    Produce a teacher behavior decision using deterministic rules only.
    Used as a fallback when Ollama is offline or returns invalid JSON.

    Decision priority:
    1. hand_raised
    2. confused
    3. no persons
    4. low attention / needs_intervention
    5. attentive (default: continue_lesson)
    """
    visual = scene.get("visual", {})
    summary = scene.get("classroom_summary", {})
    priority_actions = scene.get("priority_actions", [])

    detections = visual.get("detections", [])
    behaviors = [d.get("behavior", "") for d in detections]
    total_persons = summary.get("total_persons", visual.get("total_persons", 0))
    hand_raised_count = summary.get("hand_raised_count", 0)
    confused_count = summary.get("confused_count", 0)
    attentive_count = summary.get("attentive_count", 0)
    attention_score = summary.get("attention_score", 0.0)
    order_status = summary.get("order_status", "")

    # Determine target zone from first detection
    target_zone = "unknown"
    if detections:
        target_zone = detections[0].get("zone", "unknown")

    # ── Rule 1: Hand raised ────────────────────────────────────────────────
    if "hand_raised" in behaviors or hand_raised_count > 0:
        return {
            "teacher_behavior": "give_floor",
            "speech_darija": "تفضل، شنو هو السؤال ديالك؟",
            "speech_english": "Go ahead, what is your question?",
            "robot_action": "face_student",
            "target_zone": target_zone,
            "priority": 2,
            "reason": "A student raised their hand and is waiting to speak.",
            "confidence": 0.95,
        }

    # ── Rule 2: Confused ──────────────────────────────────────────────────
    if "confused" in behaviors or confused_count > 0:
        return {
            "teacher_behavior": "check_understanding",
            "speech_darija": "واش فهمتي؟ نقدر نشرحها بطريقة أبسط.",
            "speech_english": "Did you understand? I can explain it in a simpler way.",
            "robot_action": "explain_slowly",
            "target_zone": target_zone,
            "priority": 1,
            "reason": "One or more students appear confused.",
            "confidence": 0.93,
        }

    # ── Rule 3: No persons detected ───────────────────────────────────────
    if total_persons == 0:
        return {
            "teacher_behavior": "wait_observe",
            "speech_darija": "غادي ننتظر حتى يرجعو المتعلمين.",
            "speech_english": "I will wait until the students return.",
            "robot_action": "scan_classroom",
            "target_zone": "unknown",
            "priority": 3,
            "reason": "No students detected in the classroom.",
            "confidence": 0.99,
        }

    # ── Rule 4: Low attention or needs intervention ───────────────────────
    if attention_score < 0.3 or order_status == "needs_intervention":
        return {
            "teacher_behavior": "regain_attention",
            "speech_darija": "ركزو معايا شوية، هاد النقطة مهمة.",
            "speech_english": "Pay attention with me for a moment, this point is important.",
            "robot_action": "face_student",
            "target_zone": target_zone,
            "priority": 1,
            "reason": f"Attention score is low ({attention_score:.2f}) or order needs intervention.",
            "confidence": 0.88,
        }

    # ── Rule 5: Check priority_actions suggestion ─────────────────────────
    if priority_actions:
        suggested_action = priority_actions[0].get("action", "")
        speech_darija = priority_actions[0].get("speech_darija", "")
        if suggested_action == "give_floor":
            return {
                "teacher_behavior": "give_floor",
                "speech_darija": speech_darija or "تفضل، شنو هو السؤال ديالك؟",
                "speech_english": "Go ahead, what is your question?",
                "robot_action": "face_student",
                "target_zone": priority_actions[0].get("target", "unknown"),
                "priority": priority_actions[0].get("priority", 2),
                "reason": "Priority action from visual pipeline: give_floor.",
                "confidence": 0.85,
            }
        if suggested_action == "check_understanding":
            return {
                "teacher_behavior": "check_understanding",
                "speech_darija": speech_darija or "واش فهمتي؟",
                "speech_english": "Did you understand?",
                "robot_action": "explain_slowly",
                "target_zone": priority_actions[0].get("target", "unknown"),
                "priority": priority_actions[0].get("priority", 2),
                "reason": "Priority action from visual pipeline: check_understanding.",
                "confidence": 0.85,
            }

    # ── Rule 6: Attentive (default) ───────────────────────────────────────
    return {
        "teacher_behavior": "continue_lesson",
        "speech_darija": "مزيان، نكملو الدرس.",
        "speech_english": "Great, let's continue the lesson.",
        "robot_action": "nod",
        "target_zone": target_zone,
        "priority": 3,
        "reason": "Class appears attentive; continue lesson normally.",
        "confidence": 0.80,
    }


def repair_json_response(raw_text: str) -> Optional[dict]:
    """
    Attempt to repair and parse a potentially malformed LLM JSON response.

    Steps:
    1. Parse directly.
    2. Strip markdown fences and extract first JSON object.

    Returns a dict on success, None on failure.
    """
    return parse_llm_response(raw_text)


# ──────────────────────────────────────────────────────────────────────────────
# Main behavior engine
# ──────────────────────────────────────────────────────────────────────────────

class TeacherBehaviorEngine:
    """
    Orchestrates the full pipeline:
      scene → prompt → Ollama → parse/validate → (repair/retry) → (fallback)
    """

    def __init__(self, ollama_client: OllamaClient) -> None:
        """
        Args:
            ollama_client: A configured OllamaClient instance.
        """
        self.client = ollama_client

    def decide(self, scene: dict) -> dict:
        """
        Produce a teacher behavior decision for a single scene.

        Strategy:
        1. Check if Ollama is reachable; if not, use rule-based fallback.
        2. Build prompt and call Ollama.
        3. Parse and validate the response.
        4. If parsing fails, repair and retry once with a stricter prompt.
        5. If still invalid, fall back to rule_based_decision.

        Args:
            scene: A parsed visual scene dictionary.

        Returns:
            A validated behavior response dict.
        """
        # Check Ollama availability
        if not self.client.is_available():
            logger.warning("Ollama is not reachable. Using rule-based fallback.")
            result = rule_based_decision(scene)
            result["_source"] = "rule_based_fallback"
            return result

        # ── Attempt 1: Normal prompt ──────────────────────────────────────
        prompt = build_behavior_prompt(scene)
        first_raw = ""
        try:
            first_raw = self.client.generate(prompt)
            logger.debug("Ollama raw response (attempt 1): %s", first_raw[:300])
            parsed = repair_json_response(first_raw)

            if parsed is not None:
                is_valid, errors = validate_behavior_response(parsed)
                if is_valid:
                    parsed["_source"] = "llm"
                    return parsed
                logger.warning("LLM response failed validation: %s", errors)

        except (ConnectionError, TimeoutError, RuntimeError) as exc:
            logger.error("Ollama call failed on attempt 1: %s", exc)

        # ── Attempt 2: Strict retry ───────────────────────────────────────
        logger.info("Retrying with stricter prompt...")
        try:
            strict_prompt = build_strict_retry_prompt(scene, first_raw)
            second_raw = self.client.generate(strict_prompt)
            logger.debug("Ollama raw response (attempt 2): %s", second_raw[:300])
            parsed2 = repair_json_response(second_raw)

            if parsed2 is not None:
                is_valid, errors = validate_behavior_response(parsed2)
                if is_valid:
                    parsed2["_source"] = "llm_retry"
                    return parsed2
                logger.warning("LLM retry response still invalid: %s", errors)

        except (ConnectionError, TimeoutError, RuntimeError) as exc:
            logger.error("Ollama call failed on attempt 2: %s", exc)

        # ── Final fallback: rule-based ────────────────────────────────────
        logger.warning("Both LLM attempts failed. Using rule-based fallback.")
        fallback = rule_based_decision(scene)
        fallback["_source"] = "rule_based_fallback"
        return fallback

    def decide_batch(self, scenes: list[dict]) -> list[dict]:
        """
        Produce behavior decisions for a list of scenes.

        Args:
            scenes: List of visual scene dicts.

        Returns:
            List of behavior response dicts (same order as input).
        """
        results: list[dict] = []
        total = len(scenes)
        for idx, scene in enumerate(scenes, start=1):
            logger.info("Processing scene %d / %d ...", idx, total)
            result = self.decide(scene)
            # Attach scene metadata for traceability
            meta = scene.get("meta", {})
            result["_frame_id"] = meta.get("frame_id")
            result["_session_id"] = meta.get("session_id")
            result["_timestamp_ms"] = meta.get("timestamp_ms")
            results.append(result)
        return results

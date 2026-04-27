"""
src/prompt_builder.py — Builds structured prompts for Gemma via Ollama.
"""

import json
from typing import Optional

# ──────────────────────────────────────────────────────────────────────────────
# Static prompt components
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_ROLE = """You are TeacherBot, an intelligent behavior controller for an educational robot in a Moroccan classroom.
Your job is to analyze the classroom visual scene and decide the best teacher behavior response.
You must respond ONLY with a valid JSON object. Do NOT include markdown, code fences, explanations, or any text outside the JSON."""

ALLOWED_BEHAVIORS_TEXT = """
Allowed teacher_behavior values:
- give_floor         : Let a student speak (hand raised)
- check_understanding: Ask if students understood
- explain_again      : Re-explain a concept
- encourage          : Encourage a student
- continue_lesson    : Keep teaching normally (attentive class)
- regain_attention   : Bring back focus (low attention)
- wait_observe       : Wait for students to arrive or settle

Allowed robot_action values:
- face_student       : Turn toward the student
- point_to_student   : Point at the student
- nod                : Nod in acknowledgment
- explain_slowly     : Use slow, clear explanations
- wait               : Stay still and wait
- scan_classroom     : Rotate to scan the room

Allowed target_zone values: center, left, right, unknown
Allowed priority values: 1 (urgent), 2 (important), 3 (normal)
"""

DECISION_RULES = """
Decision Rules (apply in this priority order):
1. If any detection has behavior=hand_raised OR hand_raised_count > 0:
   → teacher_behavior = give_floor, robot_action = face_student, priority = 2
   → speech_darija = "تفضل، شنو هو السؤال ديالك؟"
   → speech_english = "Go ahead, what is your question?"
2. If any detection has behavior=confused OR confused_count > 0:
   → teacher_behavior = check_understanding or explain_again, robot_action = explain_slowly, priority = 1 or 2
   → speech_darija = "واش فهمتي؟ نقدر نشرحها بطريقة أبسط."
   → speech_english = "Did you understand? I can explain it in a simpler way."
3. If total_persons == 0:
   → teacher_behavior = wait_observe, robot_action = scan_classroom, priority = 3
   → speech_darija = "غادي ننتظر حتى يرجعو المتعلمين."
   → speech_english = "I will wait until the students return."
4. If attention_score < 0.3 OR order_status == needs_intervention:
   → teacher_behavior = regain_attention, robot_action = face_student, priority = 1
   → speech_darija = "ركزو معايا شوية، هاد النقطة مهمة."
   → speech_english = "Pay attention with me for a moment, this point is important."
5. If any detection has behavior=attentive AND attention_score >= 0.6:
   → teacher_behavior = continue_lesson, robot_action = nod, priority = 3
   → speech_darija = "مزيان، نكملو الدرس."
   → speech_english = "Great, let's continue the lesson."
6. If priority_actions list is non-empty, strongly consider the first action's 'action' field to guide your decision.
"""

OUTPUT_SCHEMA = """
You MUST respond with EXACTLY this JSON schema (no extra fields, no missing fields):
{
  "teacher_behavior": "<one of the allowed behaviors>",
  "speech_darija": "<what the robot says in Darija>",
  "speech_english": "<what the robot says in English>",
  "robot_action": "<one of the allowed actions>",
  "target_zone": "<center | left | right | unknown>",
  "priority": <1 | 2 | 3>,
  "reason": "<brief explanation of why you chose this behavior>",
  "confidence": <float between 0.0 and 1.0>
}
"""

STRICT_OUTPUT_REMINDER = """
CRITICAL: Return ONLY the JSON object. No markdown. No ```. No explanation text before or after the JSON.
"""


def build_behavior_prompt(scene: dict, strict: bool = False) -> str:
    """
    Build a full prompt string for the Gemma model.

    Args:
        scene:  The visual scene dictionary parsed from the camera pipeline JSON.
        strict: If True, adds an extra reinforcement of the strict-output requirement
                (used on retry after a failed JSON parse).

    Returns:
        A formatted prompt string ready to send to Ollama.
    """
    scene_json = json.dumps(scene, ensure_ascii=False, indent=2)

    parts = [
        "=== SYSTEM ROLE ===",
        SYSTEM_ROLE,
        "",
        "=== ALLOWED VALUES ===",
        ALLOWED_BEHAVIORS_TEXT,
        "",
        "=== DECISION RULES ===",
        DECISION_RULES,
        "",
        "=== OUTPUT SCHEMA ===",
        OUTPUT_SCHEMA,
        "",
        "=== INPUT SCENE ===",
        scene_json,
        "",
        "=== YOUR RESPONSE (JSON ONLY) ===",
    ]

    if strict:
        parts.insert(-1, STRICT_OUTPUT_REMINDER)

    return "\n".join(parts)


def build_strict_retry_prompt(scene: dict, previous_response: str) -> str:
    """
    Build a stricter retry prompt when the initial LLM response was not valid JSON.

    Args:
        scene:             The original scene dict.
        previous_response: The invalid text returned by the model on the first attempt.
    """
    base = build_behavior_prompt(scene, strict=True)
    retry_note = (
        "\n=== RETRY NOTE ===\n"
        "Your previous response was NOT valid JSON. Previous response:\n"
        f"{previous_response[:500]}\n"
        "You MUST return ONLY a valid JSON object matching the schema above. "
        "Nothing else. No explanations. No markdown."
    )
    return base + retry_note

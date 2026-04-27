# TeacherBot Behavior Engine 🤖

A complete Python behavior engine for an educational robot. It receives visual classroom scene JSON from a camera pipeline, sends it to a local **Gemma** model (via Ollama), and returns structured teacher behavior decisions — including Darija speech, robot actions, and priority levels.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Project Structure](#project-structure)
3. [How to Install Ollama](#how-to-install-ollama)
4. [Setup and Installation](#setup-and-installation)
5. [How to Run](#how-to-run)
6. [How the Visual Team Can Send JSON](#how-the-visual-team-can-send-json)
7. [Example Input and Output](#example-input-and-output)
8. [Behavior Policy Reference](#behavior-policy-reference)
9. [Offline / Fallback Mode](#offline--fallback-mode)
10. [Prompt Engineering vs Fine-Tuning](#prompt-engineering-vs-fine-tuning)
11. [Architecture Overview](#architecture-overview)

---

## Project Overview

This project implements the **behavior decision layer** of TeacherBot. It does **NOT** do any camera detection or image processing. Instead:

1. It reads a visual scene JSON file (produced by the camera/visual pipeline team).
2. It builds a structured prompt describing the classroom state and behavior rules.
3. It sends the prompt to a local **Gemma 4B** model running via Ollama.
4. It parses and validates the JSON output from Gemma.
5. If Ollama is offline or the model fails, it falls back to a rule-based decision engine.

---

## Project Structure

```
teacherbot_behavior_engine/
│
├── README.md
├── requirements.txt
├── .env.example                      # Copy to .env and configure
├── config.py                         # Loads settings from .env
├── main.py                           # CLI entry point
│
├── dataset/
│   ├── raw_visual_dataset.json       # Raw scenes from visual pipeline
│   ├── behavior_training_dataset.jsonl  # Auto-generated training data
│   └── test_scenes.json              # Scenes for evaluation
│
├── src/
│   ├── __init__.py
│   ├── ollama_client.py              # HTTP client for Ollama API
│   ├── prompt_builder.py             # Builds Gemma prompts
│   ├── behavior_engine.py            # Core engine + rule-based fallback
│   ├── dataset_builder.py            # Generates JSONL training dataset
│   ├── json_utils.py                 # JSON parsing, repair, validation
│   └── evaluator.py                  # Accuracy evaluation
│
└── tests/
    ├── test_behavior_engine.py
    └── test_dataset_builder.py
```

---

## How to Install Ollama

1. **Download and install Ollama** from [https://ollama.com](https://ollama.com)

2. **Start the Ollama server:**
   ```bash
   ollama serve
   ```

3. **Check available models:**
   ```bash
   ollama list
   ```

4. **Pull the Gemma model (if not already available):**
   ```bash
   ollama pull gemma4:4b
   ```
   > If `gemma4:4b` is not available under that exact name, check `ollama list` and update the model name in your `.env` file.

---

## Setup and Installation

```bash
# 1. Navigate to the project directory
cd teacherbot_behavior_engine

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Copy and configure the .env file
cp .env.example .env

# 4. Edit .env if needed (change model name or Ollama URL)
# OLLAMA_BASE_URL=http://localhost:11434
# OLLAMA_MODEL=gemma4:4b
```

---

## How to Run

### Run behavior engine on test scenes (batch mode)

```bash
python main.py decide --input dataset/test_scenes.json
```

Save results to a file:
```bash
python main.py decide --input dataset/test_scenes.json --output results.json
```

### Run on a single scene file

```bash
python main.py decide-one --input dataset/test_scenes.json
```

### Build the training dataset

```bash
python main.py build-dataset \
  --input dataset/raw_visual_dataset.json \
  --output dataset/behavior_training_dataset.jsonl
```

### Evaluate accuracy (with Ollama)

```bash
python main.py evaluate --input dataset/test_scenes.json
```

### Evaluate accuracy (rule-based only — no Ollama needed)

```bash
python main.py evaluate --input dataset/test_scenes.json --rule-based
```

### Run tests

```bash
pytest tests/ -v
```

---

## How the Visual Team Can Send JSON

The visual pipeline team should produce scene JSON files matching this format:

```json
{
  "meta": {
    "timestamp_ms": 38407,
    "frame_id": 75,
    "session_id": "ESTC_20260427_125301",
    "datetime": "2026-04-27T12:53:42.624681"
  },
  "visual": {
    "total_persons": 1,
    "detections": [
      {
        "zone": "center",
        "behavior": "hand_raised",
        "confidence": 0.545,
        "bbox": [0, 0, 640, 480],
        "distance": "unknown"
      }
    ],
    "objects_detected": []
  },
  "classroom_summary": {
    "hand_raised_count": 1,
    "confused_count": 0,
    "attentive_count": 0,
    "admin_entry_count": 0,
    "total_persons": 1,
    "attention_score": 0.0,
    "order_status": "needs_intervention"
  },
  "priority_actions": [
    {
      "priority": 2,
      "trigger": "hand_raised_25.4s",
      "action": "give_floor",
      "speech_darija": "تفضل",
      "target": "center"
    }
  ]
}
```

**Integration options:**
- **File-based**: Save scenes as `scene.json` and run `python main.py decide-one --input scene.json`
- **Batch**: Collect multiple frames into a JSON array and run `python main.py decide --input scenes.json`
- **Direct API call** (programmatic integration):

```python
import json
from src.ollama_client import OllamaClient
from src.behavior_engine import TeacherBehaviorEngine
import config

client = OllamaClient(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL)
engine = TeacherBehaviorEngine(ollama_client=client)

with open("scene.json", "r", encoding="utf-8") as f:
    scene = json.load(f)

decision = engine.decide(scene)
print(json.dumps(decision, ensure_ascii=False, indent=2))
```

---

## Example Input and Output

**Input scene** (`hand_raised` behavior):

```json
{
  "classroom_summary": {
    "hand_raised_count": 1,
    "attention_score": 0.0,
    "order_status": "needs_intervention",
    "total_persons": 1
  },
  "visual": {
    "detections": [{ "zone": "center", "behavior": "hand_raised" }]
  },
  "priority_actions": [{ "action": "give_floor", "target": "center" }]
}
```

**Expected output:**

```json
{
  "teacher_behavior": "give_floor",
  "speech_darija": "تفضل، شنو هو السؤال ديالك؟",
  "speech_english": "Go ahead, what is your question?",
  "robot_action": "face_student",
  "target_zone": "center",
  "priority": 2,
  "reason": "Student raised their hand and is waiting to speak.",
  "confidence": 0.95
}
```

---

## Behavior Policy Reference

| Detected State              | `teacher_behavior`    | `robot_action`   | Priority |
|-----------------------------|-----------------------|------------------|----------|
| `hand_raised` or count > 0 | `give_floor`          | `face_student`   | 2        |
| `confused` or count > 0    | `check_understanding` | `explain_slowly` | 1        |
| No students (total = 0)     | `wait_observe`        | `scan_classroom` | 3        |
| Low attention / disorder    | `regain_attention`    | `face_student`   | 1        |
| `attentive`, high score     | `continue_lesson`     | `nod`            | 3        |

---

## Offline / Fallback Mode

If Ollama is not running (e.g., during development or deployment without GPU), the engine **automatically falls back** to `rule_based_decision()`. This function requires no LLM and applies the same behavior policy deterministically.

The output dict will include `"_source": "rule_based_fallback"` to indicate which mode was used.

You can also invoke the rule-based engine directly:

```python
from src.behavior_engine import rule_based_decision

result = rule_based_decision(scene)
```

---

## Prompt Engineering vs Fine-Tuning

### What this project does: **Prompt Engineering**

This project uses **prompt-based behavior control**. We craft a detailed system prompt that:
- Defines TeacherBot's role
- Lists allowed behaviors and their rules
- Provides the full classroom scene as input
- Demands strict JSON output

The model (Gemma 4B) is used **as-is** without any weight updates. No training is performed on the model.

**Advantages:**
- Fast to iterate: change rules by editing `prompt_builder.py`
- No GPU required for training
- Works immediately with any Ollama-compatible model

### What this project also produces: **Training Dataset**

The `build-dataset` command generates `behavior_training_dataset.jsonl` — a JSONL file where each line is:

```json
{
  "input": { "scene": { ... } },
  "output": { "teacher_behavior": "give_floor", ... }
}
```

This dataset can be used for **fine-tuning** a smaller model later if needed (e.g., via Axolotl, LLaMA-Factory, or Hugging Face Trainer). Fine-tuning would bake the behavior rules into the model weights, potentially improving speed and consistency — but it requires significant compute and labeled data.

**This project does NOT fine-tune Gemma directly.** Fine-tuning can be added as a future step once sufficient real labeled data is collected.

---

## Architecture Overview

```
Visual Camera Pipeline
        ↓  JSON scene file
prompt_builder.py  →  builds structured prompt
        ↓
ollama_client.py   →  POST /api/generate  →  Ollama (Gemma 4B)
        ↓
json_utils.py      →  parse + validate JSON response
        ↓  (if invalid)
        ↓  retry with stricter prompt
        ↓  (if still invalid)
behavior_engine.py →  rule_based_decision() fallback
        ↓
Final teacher behavior JSON  →  robot controller / speech system
```

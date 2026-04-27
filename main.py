"""
main.py — CLI entry point for the TeacherBot Behavior Engine.

Commands:
  decide        — Run behavior engine on a list of scenes (JSON file).
  decide-one    — Run behavior engine on a single scene (JSON file).
  build-dataset — Convert raw visual JSON into JSONL training dataset.
  evaluate      — Evaluate engine accuracy against rule-based labels.
"""

import argparse
import json
import logging
import sys

import config
from src.ollama_client import OllamaClient
from src.behavior_engine import TeacherBehaviorEngine
from src.dataset_builder import build_dataset
from src.evaluator import evaluate_scenes, print_evaluation_report
from src.json_utils import load_json_file

# ──────────────────────────────────────────────────────────────────────────────
# Logging setup
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("teacherbot")


# ──────────────────────────────────────────────────────────────────────────────
# Command implementations
# ──────────────────────────────────────────────────────────────────────────────

def cmd_decide(args: argparse.Namespace) -> None:
    """Run the behavior engine on every scene in a JSON file."""
    logger.info("Loading scenes from: %s", args.input)
    scenes = load_json_file(args.input)

    if not isinstance(scenes, list):
        logger.error("Input file must contain a JSON array of scenes.")
        sys.exit(1)

    client = OllamaClient(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL)
    engine = TeacherBehaviorEngine(ollama_client=client)

    results = engine.decide_batch(scenes)

    output = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output)
        logger.info("Results written to: %s", args.output)
    else:
        print(output)


def cmd_decide_one(args: argparse.Namespace) -> None:
    """Run the behavior engine on a single scene JSON file."""
    logger.info("Loading single scene from: %s", args.input)
    scene = load_json_file(args.input)

    if isinstance(scene, list):
        logger.info("File contains a list; using the first element.")
        scene = scene[0]

    client = OllamaClient(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL)
    engine = TeacherBehaviorEngine(ollama_client=client)

    result = engine.decide(scene)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_build_dataset(args: argparse.Namespace) -> None:
    """Convert raw visual JSON into behavior JSONL training dataset."""
    count = build_dataset(input_path=args.input, output_path=args.output)
    logger.info("Done. %d records written to %s", count, args.output)


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Evaluate engine accuracy against rule-based expected labels."""
    logger.info("Loading scenes from: %s", args.input)
    scenes = load_json_file(args.input)

    if not isinstance(scenes, list):
        logger.error("Input file must contain a JSON array of scenes.")
        sys.exit(1)

    use_rule = getattr(args, "rule_based", False)

    if use_rule:
        logger.info("Evaluating in rule-based-only mode (no Ollama required).")
        report = evaluate_scenes(engine=None, scenes=scenes, use_rule_based=True)
    else:
        client = OllamaClient(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL)
        engine = TeacherBehaviorEngine(ollama_client=client)
        report = evaluate_scenes(engine=engine, scenes=scenes)

    print_evaluation_report(report)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        logger.info("Evaluation report saved to: %s", args.output)


# ──────────────────────────────────────────────────────────────────────────────
# CLI definition
# ──────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="teacherbot",
        description="TeacherBot Behavior Engine — JSON scene → Ollama Gemma → teacher behavior",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── decide ────────────────────────────────────────────────────────────────
    p_decide = subparsers.add_parser(
        "decide",
        help="Run behavior engine on a JSON file containing a list of scenes.",
    )
    p_decide.add_argument("--input", required=True, help="Path to scenes JSON file.")
    p_decide.add_argument("--output", default=None, help="Optional path to save results JSON.")

    # ── decide-one ────────────────────────────────────────────────────────────
    p_one = subparsers.add_parser(
        "decide-one",
        help="Run behavior engine on a single scene JSON file.",
    )
    p_one.add_argument("--input", required=True, help="Path to single scene JSON file.")

    # ── build-dataset ─────────────────────────────────────────────────────────
    p_build = subparsers.add_parser(
        "build-dataset",
        help="Convert raw visual JSON into JSONL training dataset.",
    )
    p_build.add_argument("--input", required=True, help="Path to raw_visual_dataset.json.")
    p_build.add_argument(
        "--output",
        default=config.TRAINING_DATASET_PATH,
        help="Output path for behavior_training_dataset.jsonl.",
    )

    # ── evaluate ──────────────────────────────────────────────────────────────
    p_eval = subparsers.add_parser(
        "evaluate",
        help="Evaluate behavior engine accuracy against rule-based expected labels.",
    )
    p_eval.add_argument("--input", required=True, help="Path to test scenes JSON file.")
    p_eval.add_argument("--output", default=None, help="Optional path to save evaluation JSON.")
    p_eval.add_argument(
        "--rule-based",
        action="store_true",
        help="Evaluate rule-based fallback only (no Ollama needed).",
    )

    return parser


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    logger.info("Model: %s | Ollama URL: %s", config.OLLAMA_MODEL, config.OLLAMA_BASE_URL)

    dispatch = {
        "decide": cmd_decide,
        "decide-one": cmd_decide_one,
        "build-dataset": cmd_build_dataset,
        "evaluate": cmd_evaluate,
    }

    handler = dispatch.get(args.command)
    if handler:
        handler(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

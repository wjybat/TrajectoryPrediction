"""
main.py – Full Pipeline Orchestration
======================================
Usage:
  # Run the full pipeline (build profile + predict) on the default file:
  python main.py

  # Specify a different data file and/or prediction index:
  python main.py --data data/raw/your_file.json --idx 10

  # Only rebuild the pattern report & habit profile (no prediction):
  python main.py --mode build

  # Only run prediction (requires an existing habit_profile.json):
  python main.py --mode predict --idx 8

  # Force regenerate the habit profile even if cached:
  python main.py --force-profile
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import config
from pipeline.data_loader import discover_simulation_files, get_same_group_history, load_dataset
from pipeline.pattern_miner import build_pattern_report, save_pattern_report
from pipeline.habit_summarizer import generate_habit_profile, format_habit_profile_text
from pipeline.language_utils import build_observed_label_space
from pipeline.retriever import TrajectoryRetriever
from pipeline.predictor import predict_next_activities
from pipeline.evaluator import (
    run_evaluation,
    save_eval_report,
    print_eval_report,
)
from pipeline.time_utils import get_time_slot


# ─────────────────────────────────────────────────────────────────────────────

def _print_separator(title: str = "") -> None:
    width = 65
    if title:
        print(f"\n{'─' * 3} {title} {'─' * max(0, width - len(title) - 5)}")
    else:
        print("─" * width)


def _build_artifact_paths(data_input: str) -> dict:
    resolved_input = config.resolve_data_input_path(data_input)
    return {
        "input_path": str(resolved_input),
        "dataset_name": config.get_dataset_name(resolved_input),
        "source_files": discover_simulation_files(resolved_input),
        "processed_dir": config.get_dataset_processed_dir(resolved_input),
        "pattern_report_path": config.get_pattern_report_path(resolved_input),
        "habit_profile_path": config.get_habit_profile_path(resolved_input),
        "eval_report_path": config.get_eval_report_path(resolved_input),
    }


def _ensure_compatible_profile(data: object, artifact_paths: dict, force_profile: bool = False) -> dict:
    report = build_pattern_report(data)
    return generate_habit_profile(
        pattern_report=report,
        save_path=str(artifact_paths["habit_profile_path"]),
        force_regenerate=force_profile,
    )


def _display_prediction(prediction: dict, ground_truth: list) -> None:
    _print_separator("PREDICTION RESULTS")
    print(f"Summary: {prediction.get('prediction_summary', '')}\n")

    for i, act in enumerate(prediction.get("predicted_activities", []), start=1):
        conf_bar = "█" * int(act.get("confidence", 0) * 10)
        print(
            f"  [{i}] {act.get('estimated_start_time', '?')}  "
            f"{act['activity_name']}  ({act.get('room', '?')}, "
            f"~{act.get('estimated_duration_minutes', '?')} min)"
        )
        print(f"       Confidence : {conf_bar:<10}  {act.get('confidence', 0):.0%}")
        print(f"       Reasoning  : {act.get('reasoning', '')}")
        for ev in act.get("sub_events", []):
            print(f"         ↳ {ev['event_name']} [{ev['event_type']}] ~{ev.get('estimated_duration_minutes', '?')} min")
        print()

    _print_separator("GROUND TRUTH (actual next activities)")
    for i, act in enumerate(ground_truth, start=1):
        print(
            f"  [{i}] {act['start_time']}  {act['activity_name']}"
            f"  ({act['room']}, ~{act['duration_min']} min)"
        )
        for ev in act.get("events", []):
            print(f"         ↳ {ev['name']} [{ev['event_type']}] ~{ev['duration_min']} min")
    print()


def _simple_eval(prediction: dict, ground_truth: list) -> None:
    """Quick activity-name accuracy check (top-1, top-3)."""
    pred_names = [
        a["activity_name"]
        for a in prediction.get("predicted_activities", [])
    ]
    gt_names = [a["activity_name"] for a in ground_truth]

    _print_separator("SIMPLE EVALUATION")
    matches = 0
    for i, (p, g) in enumerate(zip(pred_names, gt_names), start=1):
        hit = "✓" if p == g else "✗"
        print(f"  Step {i}: pred={p!r:20s}  gt={g!r:20s}  {hit}")
        if p == g:
            matches += 1
    if gt_names:
        n = min(len(pred_names), len(gt_names))
        print(f"\n  Activity-name accuracy: {matches}/{n} = {matches/n:.0%}\n")


# ─────────────────────────────────────────────────────────────────────────────

def run_build(data_input: str, artifact_paths: dict, force_profile: bool = False) -> tuple:
    """Load data → mine patterns → generate habit profile.  Returns (data, profile)."""
    _print_separator("Step 1 · Load simulation data")
    data = load_dataset(data_input)
    print(f"  Dataset: {artifact_paths['dataset_name']}")
    print(f"  Source : {artifact_paths['input_path']}")
    print(f"  Files  : {len(artifact_paths['source_files'])} JSON file(s)")
    print(
        f"  Loaded: {len(data.activities)} activities | "
        f"{len(data.events_flat)} events | "
        f"{len(data.action_steps_flat)} action_steps | "
        f"{len(data.trajectories_flat)} trajectory segments"
    )
    print(f"  Resident: {data.resident_profile[:60].strip()}…")

    _print_separator("Step 2 · Mine behavior patterns")
    report = build_pattern_report(data)
    os.makedirs(artifact_paths["processed_dir"], exist_ok=True)
    report_path = str(artifact_paths["pattern_report_path"])
    save_pattern_report(report, report_path)
    print(f"  Pattern report saved → {report_path}")
    print(f"  Activity timeline ({report['activity_count']} items):")
    for line in report["timeline"]:
        print(f"    {line}")

    _print_separator("Step 3 · Generate habit profile via LLM (Phase 2)")
    profile = generate_habit_profile(
        pattern_report=report,
        save_path=str(artifact_paths["habit_profile_path"]),
        force_regenerate=force_profile,
    )
    print(f"  overall_description: {profile.get('overall_description','')}")

    return data, profile


def run_predict(
    data: object,
    profile: dict,
    artifact_paths: dict,
    prediction_index: int,
    n_steps: int = 3,
    top_k: int = None,
    retrieval_mode: str = None,
    history_window: int = None,
) -> dict:
    """Retrieve similar trajectories, call predictor, display results."""
    top_k = top_k or config.TOP_K_SIMILAR
    retrieval_mode = retrieval_mode or config.RETRIEVAL_MODE
    history_window = history_window or config.RETRIEVAL_HISTORY_WINDOW

    acts = data.activities  # already sorted

    # Clamp index
    if prediction_index < 0 or prediction_index >= len(acts):
        prediction_index = min(max(prediction_index, 0), len(acts) - 2)

    query_act = acts[prediction_index]
    ts        = get_time_slot(query_act.end_time)

    _print_separator(f"Step 4 · Prediction setup  (after activity #{prediction_index})")
    print(f"  Query activity : {query_act.name}")
    print(f"  Room           : {query_act.room}")
    print(f"  End time       : {query_act.end_time.strftime('%H:%M')} ({ts})")
    print(f"  Predicting next {n_steps} activities…")

    # Recent history (same-day activities before query point)
    recent_history = [
        {
            "activity_name": a.name,
            "activity_type": a.activity_type,
            "room":          a.room,
            "time_slot":     get_time_slot(a.start_time),
            "start_time":    a.start_time.strftime("%H:%M"),
            "duration_min":  round(a.duration_minutes, 1),
        }
        for a in get_same_group_history(acts, prediction_index)
    ]

    current_events = [
        {
            "name":         ev.name,
            "event_type":   ev.event_type,
            "room":         ev.room,
            "duration_min": round(ev.duration_minutes, 1),
        }
        for ev in query_act.events
    ]
    observed_labels = build_observed_label_space(acts)

    _print_separator("Step 5 · Retrieve similar trajectories (Phase 3a)")
    retriever = TrajectoryRetriever(
        data,
        mode=retrieval_mode,
        history_window=history_window,
    )
    examples  = retriever.retrieve(
        activity_name=query_act.name,
        activity_type=query_act.activity_type,
        room=query_act.room,
        time_slot=ts,
        top_k=top_k,
        query_activity_id=query_act.activity_id,
        recent_history=recent_history,
        duration_min=round(query_act.duration_minutes, 1),
        events=current_events,
        exclude_activity_id=query_act.activity_id,
    )
    print(
        f"  Retrieved {len(examples)} similar example(s) "
        f"via {retriever.effective_mode} retrieval:"
    )
    for ex in examples:
        print(
            f"    • {ex['activity_name']} ({ex['room']}, {ex['time_slot']}) "
            f"score={ex.get('retrieval_score', 0.0):.3f}"
        )

    examples_text     = retriever.format_examples_text(examples)
    habit_profile_text = format_habit_profile_text(profile)

    _print_separator("Step 6 · LLM prediction (Phase 3b)")
    prediction = predict_next_activities(
        activity_name=query_act.name,
        activity_type=query_act.activity_type,
        room=query_act.room,
        current_time=query_act.end_time.strftime("%H:%M"),
        time_slot=ts,
        habit_profile_text=habit_profile_text,
        retrieved_examples_text=examples_text,
        recent_history=recent_history,
        observed_labels=observed_labels,
        n_steps=n_steps,
    )

    # Save prediction
    pred_path = str(config.get_prediction_output_path(artifact_paths["input_path"], prediction_index))
    os.makedirs(artifact_paths["processed_dir"], exist_ok=True)
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(prediction, f, ensure_ascii=False, indent=2)
    print(f"  Prediction saved → {pred_path}")

    # Ground truth for comparison
    events_by_act = {}
    for ev in data.events_flat:
        events_by_act.setdefault(ev.activity_id, []).append(ev)
    for k in events_by_act:
        events_by_act[k].sort(key=lambda e: e.start_time)

    ground_truth = []
    for act in acts[prediction_index + 1 : prediction_index + 1 + n_steps]:
        ground_truth.append({
            "activity_name": act.name,
            "activity_type": act.activity_type,
            "room":          act.room,
            "start_time":    act.start_time.strftime("%H:%M"),
            "duration_min":  round(act.duration_minutes, 1),
            "events": [
                {
                    "name":         ev.name,
                    "event_type":   ev.event_type,
                    "duration_min": round(ev.duration_minutes, 1),
                }
                for ev in events_by_act.get(act.activity_id, [])
            ],
        })

    _display_prediction(prediction, ground_truth)
    _simple_eval(prediction, ground_truth)

    return prediction


# ─────────────────────────────────────────────────────────────────────────────

def run_eval(
    data: object,
    profile: dict,
    artifact_paths: dict,
    n_steps: int = 3,
    top_k: int = None,
    max_samples: int = None,
    min_history: int = None,
    inter_call_delay: float = None,
    retrieval_mode: str = None,
    history_window: int = None,
) -> None:
    """Run batch evaluation and print/save the report."""
    max_samples       = max_samples       or config.EVAL_MAX_SAMPLES
    min_history       = min_history       or config.EVAL_MIN_HISTORY
    inter_call_delay  = inter_call_delay  if inter_call_delay is not None else config.EVAL_INTER_CALL_DELAY
    retrieval_mode    = retrieval_mode or config.RETRIEVAL_MODE
    history_window    = history_window or config.RETRIEVAL_HISTORY_WINDOW

    _print_separator("Batch Evaluation · Phase 3 pipeline × N samples")
    print(
        f"  Total activities   : {len(data.activities)}\n"
        f"  n_steps per query  : {n_steps}\n"
        f"  max_samples        : {max_samples}\n"
        f"  min_history        : {min_history}\n"
        f"  top_k (RAG)        : {top_k or config.TOP_K_SIMILAR}\n"
        f"  retrieval_mode     : {retrieval_mode}\n"
        f"  history_window     : {history_window}\n"
        f"  inter_call_delay   : {inter_call_delay}s"
    )

    samples, metrics = run_evaluation(
        data=data,
        profile=profile,
        n_steps=n_steps,
        top_k=top_k,
        min_history=min_history,
        max_samples=max_samples,
        inter_call_delay=inter_call_delay,
        retrieval_mode=retrieval_mode,
        history_window=history_window,
    )

    print_eval_report(metrics)

    os.makedirs(artifact_paths["processed_dir"], exist_ok=True)
    save_eval_report(metrics, samples, str(artifact_paths["eval_report_path"]))
    print(f"  Full report saved → {artifact_paths['eval_report_path']}")


# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Home trajectory prediction pipeline"
    )
    parser.add_argument(
        "--data",
        default="data/raw/2-housewife",
        help="Path to a raw simulation JSON file or a dataset directory under data/raw",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "build", "predict", "eval"],
        default="full",
        help="'full'=build+predict  'build'=only build profile  'predict'=only predict  'eval'=batch evaluation",
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=config.EVAL_MAX_SAMPLES,
        help="Max number of LLM calls (evaluation samples)",
    )
    parser.add_argument(
        "--eval-min-history",
        type=int,
        default=config.EVAL_MIN_HISTORY,
        help="Min activities before a query point in evaluation",
    )
    parser.add_argument(
        "--eval-delay",
        type=float,
        default=config.EVAL_INTER_CALL_DELAY,
        help="Seconds to wait between consecutive LLM calls during evaluation",
    )
    parser.add_argument(
        "--idx",
        type=int,
        default=10,
        help="Index of the activity after which to predict (0-based)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=config.PREDICT_N_STEPS,
        help="Number of future activities to predict",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=config.TOP_K_SIMILAR,
        help="Number of similar historical trajectories to retrieve (RAG)",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["symbolic", "embedding", "hybrid"],
        default=config.RETRIEVAL_MODE,
        help="Retriever scoring mode",
    )
    parser.add_argument(
        "--history-window",
        type=int,
        default=config.RETRIEVAL_HISTORY_WINDOW,
        help="How many recent activities to encode into retrieval context",
    )
    parser.add_argument(
        "--force-profile",
        action="store_true",
        help="Force regenerate the habit profile even if a cached version exists",
    )
    args = parser.parse_args()
    artifact_paths = _build_artifact_paths(args.data)

    if args.mode in ("full", "build"):
        data, profile = run_build(
            artifact_paths["input_path"],
            artifact_paths,
            force_profile=args.force_profile,
        )

    if args.mode in ("full", "predict"):
        if args.mode == "predict":
            # Load pre-built artefacts
            _print_separator("Loading pre-built artefacts")
            print(f"  Dataset: {artifact_paths['dataset_name']}")
            print(f"  Source : {artifact_paths['input_path']}")
            data = load_dataset(artifact_paths["input_path"])
            if not Path(artifact_paths["habit_profile_path"]).exists():
                raise FileNotFoundError(
                    f"Habit profile not found at {artifact_paths['habit_profile_path']}. "
                    "Run with --mode build first."
                )
            profile = _ensure_compatible_profile(
                data,
                artifact_paths,
                force_profile=args.force_profile,
            )
            print(f"  Loaded habit profile from {artifact_paths['habit_profile_path']}")

        run_predict(
            data=data,
            profile=profile,
            artifact_paths=artifact_paths,
            prediction_index=args.idx,
            n_steps=args.steps,
            top_k=args.top_k,
            retrieval_mode=args.retrieval_mode,
            history_window=args.history_window,
        )

    if args.mode == "eval":
        _print_separator("Loading artefacts for evaluation")
        print(f"  Dataset: {artifact_paths['dataset_name']}")
        print(f"  Source : {artifact_paths['input_path']}")
        data = load_dataset(artifact_paths["input_path"])
        if not Path(artifact_paths["habit_profile_path"]).exists():
            raise FileNotFoundError(
                f"Habit profile not found at {artifact_paths['habit_profile_path']}. "
                "Run with --mode build first."
            )
        profile = _ensure_compatible_profile(
            data,
            artifact_paths,
            force_profile=args.force_profile,
        )
        print(f"  Loaded habit profile from {artifact_paths['habit_profile_path']}")

        run_eval(
            data=data,
            profile=profile,
            artifact_paths=artifact_paths,
            n_steps=args.steps,
            top_k=args.top_k,
            max_samples=args.eval_samples,
            min_history=args.eval_min_history,
            inter_call_delay=args.eval_delay,
            retrieval_mode=args.retrieval_mode,
            history_window=args.history_window,
        )


if __name__ == "__main__":
    main()

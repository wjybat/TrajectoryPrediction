"""
pipeline/evaluator.py – Batch Evaluation
=========================================
Runs a sliding-window batch evaluation over the activity sequence.

For each sampled prediction point i:
    - Context  : same-day activities before activities[i]
  - Query    : activities[i]          (the "current" activity)
    - GT       : the next n same-day activities after activities[i]
  - Pred     : LLM output via full Phase-3 pipeline

Metrics computed
────────────────
Per step (step 1, 2, …, n_steps):
  activity_name_exact_acc   exact string match
  activity_name_fuzzy_acc   SequenceMatcher ratio ≥ 0.5
  activity_type_acc         activity_type label match
  room_acc                  room label match
  time_mae_min              |pred_start – gt_start| (minutes)

Per sample:
  sequence_ned              Normalised Edit Distance over name list [0, 1]
  sequence_exact_match      all n_steps name-exact matches

Aggregate (over all valid samples):
  Overall + per-step breakdown
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import config
from pipeline.data_loader import SimulationData, get_same_group_future, get_same_group_history
from pipeline.habit_summarizer import format_habit_profile_text
from pipeline.language_utils import build_observed_label_space
from pipeline.retriever import TrajectoryRetriever
from pipeline.predictor import predict_next_activities
from pipeline.time_utils import get_time_slot


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class StepMetrics:
    step: int                           # 1-based
    gt_activity_name: str
    pred_activity_name: str
    gt_room: str
    pred_room: str
    gt_type: str
    pred_type: str
    gt_start_time: str
    pred_start_time: str
    activity_name_exact: bool
    activity_name_fuzzy: bool
    activity_type_match: bool
    room_match: bool
    time_mae_min: Optional[float]       # None if time parsing fails


@dataclass
class SampleResult:
    query_idx: int
    query_activity: str
    n_steps: int
    step_metrics: List[StepMetrics] = field(default_factory=list)
    sequence_ned: float = 1.0           # Normalised Edit Distance [0, 1]
    sequence_exact_match: bool = False
    error: Optional[str] = None         # Non-None when prediction failed


# ── Metric helpers ─────────────────────────────────────────────────────────────

def _fuzzy_match(a: str, b: str, threshold: float = 0.5) -> bool:
    a = _normalise_label(a)
    b = _normalise_label(b)
    if not a or not b:
        return False
    return SequenceMatcher(None, a, b).ratio() >= threshold


def _normalise_label(text: str) -> str:
    return " ".join((text or "").strip().casefold().split())


def _time_to_minutes(t: str) -> Optional[int]:
    """Parse 'HH:MM' → total minutes from midnight.  Returns None on failure."""
    try:
        parts = t.strip().split(":")
        return int(parts[0]) * 60 + int(parts[1])
    except Exception:
        return None


def _levenshtein(a: List[str], b: List[str]) -> int:
    """Standard dynamic-programming Levenshtein distance on two string lists."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n]


def _normalized_edit_distance(pred_names: List[str], gt_names: List[str]) -> float:
    """NED = Levenshtein / max(len_pred, len_gt).  Returns 0.0 when both are empty."""
    if not pred_names and not gt_names:
        return 0.0
    denom = max(len(pred_names), len(gt_names))
    return _levenshtein(pred_names, gt_names) / denom


# ── Ground truth builder ───────────────────────────────────────────────────────

def _build_ground_truth(data: SimulationData, start_idx: int, n_steps: int) -> List[Dict]:
    gt = []
    for act in get_same_group_future(data.activities, start_idx, n_steps):
        gt.append({
            "activity_name": act.name,
            "activity_type": act.activity_type,
            "room":          act.room,
            "start_time":    act.start_time.strftime("%H:%M"),
            "duration_min":  round(act.duration_minutes, 1),
        })
    return gt


# ── Per-sample evaluation ──────────────────────────────────────────────────────

def _eval_one_sample(
    data: SimulationData,
    retriever: TrajectoryRetriever,
    habit_text: str,
    query_idx: int,
    n_steps: int,
    top_k: int,
) -> SampleResult:
    acts = data.activities
    query_act = acts[query_idx]
    ts = get_time_slot(query_act.end_time)

    recent_history = [
        {
            "activity_name": a.name,
            "activity_type": a.activity_type,
            "room":          a.room,
            "time_slot":     get_time_slot(a.start_time),
            "start_time":    a.start_time.strftime("%H:%M"),
            "duration_min":  round(a.duration_minutes, 1),
        }
        for a in get_same_group_history(acts, query_idx)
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

    examples = retriever.retrieve(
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
    examples_text = retriever.format_examples_text(examples)
    ground_truth  = _build_ground_truth(data, query_idx + 1, n_steps)

    try:
        prediction = predict_next_activities(
            activity_name=query_act.name,
            activity_type=query_act.activity_type,
            room=query_act.room,
            current_time=query_act.end_time.strftime("%H:%M"),
            time_slot=ts,
            habit_profile_text=habit_text,
            retrieved_examples_text=examples_text,
            recent_history=recent_history,
            observed_labels=observed_labels,
            n_steps=n_steps,
        )
    except Exception as exc:
        return SampleResult(
            query_idx=query_idx,
            query_activity=query_act.name,
            n_steps=n_steps,
            error=str(exc),
        )

    pred_acts = prediction.get("predicted_activities", [])
    n_compare = min(len(pred_acts), len(ground_truth))

    step_metrics: List[StepMetrics] = []
    for i in range(n_compare):
        pa = pred_acts[i]
        ga = ground_truth[i]

        pred_name = pa.get("activity_name", "")
        gt_name   = ga["activity_name"]
        pred_time = pa.get("estimated_start_time", "")
        gt_time   = ga["start_time"]

        pred_min = _time_to_minutes(pred_time)
        gt_min   = _time_to_minutes(gt_time)
        mae = abs(pred_min - gt_min) if (pred_min is not None and gt_min is not None) else None

        step_metrics.append(StepMetrics(
            step=i + 1,
            gt_activity_name=gt_name,
            pred_activity_name=pred_name,
            gt_room=ga["room"],
            pred_room=pa.get("room", ""),
            gt_type=ga["activity_type"],
            pred_type=pa.get("activity_type", ""),
            gt_start_time=gt_time,
            pred_start_time=pred_time,
            activity_name_exact=(_normalise_label(pred_name) == _normalise_label(gt_name)),
            activity_name_fuzzy=_fuzzy_match(pred_name, gt_name),
            activity_type_match=(_normalise_label(pa.get("activity_type", "")) == _normalise_label(ga["activity_type"])),
            room_match=(_normalise_label(pa.get("room", "")) == _normalise_label(ga["room"])),
            time_mae_min=mae,
        ))

    pred_names = [pa.get("activity_name", "") for pa in pred_acts[:n_steps]]
    gt_names   = [ga["activity_name"] for ga in ground_truth]
    ned = _normalized_edit_distance(pred_names, gt_names)
    exact = (
        len(step_metrics) == len(ground_truth) > 0
        and all(sm.activity_name_exact for sm in step_metrics)
    )

    return SampleResult(
        query_idx=query_idx,
        query_activity=query_act.name,
        n_steps=n_steps,
        step_metrics=step_metrics,
        sequence_ned=ned,
        sequence_exact_match=exact,
    )


# ── Sampling strategy ──────────────────────────────────────────────────────────

def _sample_indices(
    activities: List,
    n_steps: int,
    min_history: int,
    max_samples: int,
) -> List[int]:
    """Return evenly-spaced indices with enough same-day history and future context."""
    valid = [
        idx
        for idx in range(len(activities))
        if len(get_same_group_history(activities, idx)) >= min_history
        and len(get_same_group_future(activities, idx + 1, n_steps)) >= n_steps
    ]
    if not valid:
        return []
    if len(valid) <= max_samples:
        return valid
    # evenly spaced (guarantees first and last are included)
    step = (len(valid) - 1) / (max_samples - 1)
    return sorted({valid[round(i * step)] for i in range(max_samples)})


# ── Main evaluation entry point ────────────────────────────────────────────────

def run_evaluation(
    data: SimulationData,
    profile: dict,
    n_steps: int = 3,
    top_k: Optional[int] = None,
    min_history: int = 3,
    max_samples: int = 10,
    inter_call_delay: float = 1.0,
    retrieval_mode: Optional[str] = None,
    history_window: Optional[int] = None,
) -> Tuple[List[SampleResult], dict]:
    """
    Run batch evaluation and return (samples_list, aggregated_metrics_dict).

    Args:
        data:              Parsed simulation data.
        profile:           Habit profile dict (Phase 2 output).
        n_steps:           Number of future activities to predict per sample.
        top_k:             Retrieved few-shot examples per query (defaults to config).
        min_history:       Minimum same-day activities required before the query point.
        max_samples:       Cap on total number of LLM calls.
        inter_call_delay:  Seconds to wait between consecutive LLM calls.

    Returns:
        Tuple of (list[SampleResult], metrics_dict).
    """
    top_k = top_k or config.TOP_K_SIMILAR
    retrieval_mode = retrieval_mode or config.RETRIEVAL_MODE
    history_window = history_window or config.RETRIEVAL_HISTORY_WINDOW
    retriever  = TrajectoryRetriever(
        data,
        mode=retrieval_mode,
        history_window=history_window,
    )
    habit_text = format_habit_profile_text(profile)

    indices = _sample_indices(
        activities=data.activities,
        n_steps=n_steps,
        min_history=min_history,
        max_samples=max_samples,
    )

    if not indices:
        print("  [evaluator] No valid indices found – dataset too small under the current same-day boundary settings.")
        return [], {"n_total": 0, "n_valid": 0, "n_failed": 0}

    print(f"  Evaluating {len(indices)} sample(s)  n_steps={n_steps}  top_k={top_k}")
    print(f"  Query indices: {indices}\n")

    samples: List[SampleResult] = []
    for k, idx in enumerate(indices, start=1):
        act_name = data.activities[idx].name
        print(f"  [{k:>2}/{len(indices)}] idx={idx:<3}  query='{act_name}'")
        result = _eval_one_sample(
            data=data,
            retriever=retriever,
            habit_text=habit_text,
            query_idx=idx,
            n_steps=n_steps,
            top_k=top_k,
        )
        if result.error:
            print(f"           ✗ Error: {result.error}")
        else:
            n_exact = sum(sm.activity_name_exact for sm in result.step_metrics)
            n_fuzzy = sum(sm.activity_name_fuzzy for sm in result.step_metrics)
            n_room  = sum(sm.room_match for sm in result.step_metrics)
            n_type  = sum(sm.activity_type_match for sm in result.step_metrics)
            n_cmp   = len(result.step_metrics)
            print(
                f"           ✓ name_exact={n_exact}/{n_cmp}  "
                f"name_fuzzy={n_fuzzy}/{n_cmp}  "
                f"room={n_room}/{n_cmp}  "
                f"type={n_type}/{n_cmp}  "
                f"NED={result.sequence_ned:.3f}"
            )
        samples.append(result)
        if k < len(indices):
            time.sleep(inter_call_delay)

    metrics = compute_metrics(samples, n_steps)
    metrics["retrieval_mode"] = retriever.effective_mode
    metrics["history_window"] = retriever.history_window
    return samples, metrics


# ── Metric aggregation ─────────────────────────────────────────────────────────

def compute_metrics(samples: List[SampleResult], n_steps: int) -> dict:
    """Aggregate metrics over all samples into a summary dict."""
    valid   = [s for s in samples if not s.error]
    n_valid = len(valid)

    if n_valid == 0:
        return {
            "n_total": len(samples),
            "n_valid": 0,
            "n_failed": len(samples),
            "error": "All samples failed – no metrics to compute.",
        }

    # Per-step accumulators
    per_step_acc: Dict[int, Dict] = {
        s: {"name_exact": [], "name_fuzzy": [], "type_match": [], "room_match": [], "mae": []}
        for s in range(1, n_steps + 1)
    }
    for sample in valid:
        for sm in sample.step_metrics:
            acc = per_step_acc[sm.step]
            acc["name_exact"].append(int(sm.activity_name_exact))
            acc["name_fuzzy"].append(int(sm.activity_name_fuzzy))
            acc["type_match"].append(int(sm.activity_type_match))
            acc["room_match"].append(int(sm.room_match))
            if sm.time_mae_min is not None:
                acc["mae"].append(sm.time_mae_min)

    def _mean(lst: list) -> Optional[float]:
        return round(sum(lst) / len(lst), 4) if lst else None

    per_step_metrics: Dict[str, dict] = {}
    for step, acc in per_step_acc.items():
        per_step_metrics[f"step_{step}"] = {
            "activity_name_exact_acc": _mean(acc["name_exact"]),
            "activity_name_fuzzy_acc": _mean(acc["name_fuzzy"]),
            "activity_type_acc":       _mean(acc["type_match"]),
            "room_acc":                _mean(acc["room_match"]),
            "time_mae_min":            _mean(acc["mae"]),
        }

    # Flatten all steps for overall stats
    all_exact = [int(sm.activity_name_exact) for s in valid for sm in s.step_metrics]
    all_fuzzy = [int(sm.activity_name_fuzzy) for s in valid for sm in s.step_metrics]
    all_type  = [int(sm.activity_type_match) for s in valid for sm in s.step_metrics]
    all_room  = [int(sm.room_match)          for s in valid for sm in s.step_metrics]
    all_mae   = [sm.time_mae_min for s in valid for sm in s.step_metrics if sm.time_mae_min is not None]
    all_ned   = [s.sequence_ned for s in valid]
    seq_exact = [int(s.sequence_exact_match) for s in valid]

    overall = {
        "activity_name_exact_acc":   _mean(all_exact),
        "activity_name_fuzzy_acc":   _mean(all_fuzzy),
        "activity_type_acc":         _mean(all_type),
        "room_acc":                  _mean(all_room),
        "time_mae_min":              _mean(all_mae),
        "sequence_ned":              _mean(all_ned),
        "sequence_exact_match_rate": _mean(seq_exact),
    }

    return {
        "n_total":  len(samples),
        "n_valid":  n_valid,
        "n_failed": len(samples) - n_valid,
        "overall":  overall,
        "per_step": per_step_metrics,
    }


# ── Report I/O ─────────────────────────────────────────────────────────────────

def save_eval_report(
    metrics: dict,
    samples: List[SampleResult],
    path: str,
) -> None:
    """Serialise metrics + per-sample details to a JSON file."""
    report = {
        "metrics": metrics,
        "samples": [
            {
                "query_idx":            s.query_idx,
                "query_activity":       s.query_activity,
                "error":                s.error,
                "sequence_ned":         s.sequence_ned,
                "sequence_exact_match": s.sequence_exact_match,
                "steps": [
                    {
                        "step":                    sm.step,
                        "gt_activity_name":        sm.gt_activity_name,
                        "pred_activity_name":      sm.pred_activity_name,
                        "gt_room":                 sm.gt_room,
                        "pred_room":               sm.pred_room,
                        "gt_type":                 sm.gt_type,
                        "pred_type":               sm.pred_type,
                        "gt_start_time":           sm.gt_start_time,
                        "pred_start_time":         sm.pred_start_time,
                        "activity_name_exact":     sm.activity_name_exact,
                        "activity_name_fuzzy":     sm.activity_name_fuzzy,
                        "activity_type_match":     sm.activity_type_match,
                        "room_match":              sm.room_match,
                        "time_mae_min":            sm.time_mae_min,
                    }
                    for sm in s.step_metrics
                ],
            }
            for s in samples
        ],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def print_eval_report(metrics: dict) -> None:
    """Pretty-print the aggregated evaluation report to stdout."""
    sep = "─" * 65

    print(f"\n{sep}")
    print("  EVALUATION REPORT")
    print(sep)

    n_total  = metrics.get("n_total", 0)
    n_valid  = metrics.get("n_valid", 0)
    n_failed = metrics.get("n_failed", 0)
    print(f"  Samples : {n_total} total  |  {n_valid} succeeded  |  {n_failed} failed")

    if "error" in metrics:
        print(f"\n  {metrics['error']}")
        print(sep)
        return

    overall = metrics.get("overall", {})
    print(f"\n  {'OVERALL':─<57}")
    _print_metric_row("Activity name  (exact)", overall.get("activity_name_exact_acc"))
    _print_metric_row("Activity name  (fuzzy)", overall.get("activity_name_fuzzy_acc"))
    _print_metric_row("Activity type  match  ", overall.get("activity_type_acc"))
    _print_metric_row("Room match            ", overall.get("room_acc"))
    _print_metric_row("Time MAE (min)        ", overall.get("time_mae_min"), is_error=True)
    _print_metric_row("Sequence NED          ", overall.get("sequence_ned"), is_error=True)
    _print_metric_row("Seq exact-match rate  ", overall.get("sequence_exact_match_rate"))

    per_step = metrics.get("per_step", {})
    if per_step:
        print(f"\n  {'PER-STEP BREAKDOWN':─<57}")
        # Header
        col_w = 14
        headers = ["Metric"] + [k.replace("_", " ").upper() for k in sorted(per_step)]
        print("  " + "  ".join(f"{h:<{col_w}}" for h in headers))
        print("  " + "  ".join("─" * col_w for _ in headers))

        metric_keys = [
            ("name_exact", "activity_name_exact_acc", False),
            ("name_fuzzy", "activity_name_fuzzy_acc", False),
            ("type acc",   "activity_type_acc",       False),
            ("room acc",   "room_acc",                False),
            ("time MAE",   "time_mae_min",             True),
        ]
        for label, key, is_err in metric_keys:
            row = [f"{label:<{col_w}}"]
            for step_key in sorted(per_step):
                val = per_step[step_key].get(key)
                if val is None:
                    row.append(f"{'N/A':<{col_w}}")
                elif is_err:
                    row.append(f"{val:<{col_w}.2f}")
                else:
                    row.append(f"{val * 100:<{col_w}.1f}%")
            print("  " + "  ".join(row))

    print(sep)


def _print_metric_row(label: str, value: Optional[float], is_error: bool = False) -> None:
    if value is None:
        print(f"    {label} :  N/A")
    elif is_error:
        print(f"    {label} :  {value:.2f}")
    else:
        bar = "█" * round(value * 20)
        print(f"    {label} :  {value * 100:5.1f}%  {bar}")

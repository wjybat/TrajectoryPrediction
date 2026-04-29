"""
Phase 1b – Statistical Pattern Mining
Extracts numeric/structural behavior patterns from the loaded data.
These patterns feed Phase 2 (LLM habit summarisation) as compressed input.

Output: a single `PatternReport` (dict) ready for JSON serialisation.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Dict, List

from pipeline.data_loader import SimulationData, get_activity_sequence_group
from pipeline.time_utils import get_time_slot


# ── Sequence extraction ───────────────────────────────────────────────────────

def _activity_sequence(data: SimulationData) -> List[Dict]:
    """Flat, time-ordered list of activity dicts."""
    return [
        {
            "activity_id":   act.activity_id,
            "activity_name": act.name,
            "activity_type": act.activity_type,
            "room":          act.room,
            "sequence_group": get_activity_sequence_group(act.activity_id, act.start_time),
            "time_slot":     get_time_slot(act.start_time),
            "start_time":    act.start_time.strftime("%H:%M"),
            "end_time":      act.end_time.strftime("%H:%M"),
            "duration_min":  round(act.duration_minutes, 1),
            "event_names":   [ev.name for ev in act.events],
            "event_types":   list(dict.fromkeys(ev.event_type for ev in act.events)),
        }
        for act in data.activities
    ]


# ── Transition matrix ─────────────────────────────────────────────────────────

def _transition_matrix(seq: List[Dict]) -> Dict[str, int]:
    """Bigram (A → B) transition counts, serialised as 'A→B' strings."""
    counts: Counter = Counter()
    for i in range(len(seq) - 1):
        if seq[i]["sequence_group"] != seq[i + 1]["sequence_group"]:
            continue
        key = f"{seq[i]['activity_name']}→{seq[i+1]['activity_name']}"
        counts[key] += 1
    return dict(counts.most_common())


# ── Time-slot patterns ────────────────────────────────────────────────────────

def _time_slot_patterns(seq: List[Dict]) -> Dict[str, Dict]:
    slot_data: Dict[str, Dict] = defaultdict(
        lambda: {"activity_types": Counter(), "rooms": Counter(), "activities": Counter()}
    )
    for item in seq:
        s = item["time_slot"]
        slot_data[s]["activity_types"][item["activity_type"]] += 1
        slot_data[s]["rooms"][item["room"]] += 1
        slot_data[s]["activities"][item["activity_name"]] += 1

    result: Dict[str, Dict] = {}
    slot_order = ["morning", "noon", "afternoon", "evening", "night"]
    for slot in slot_order:
        if slot not in slot_data:
            continue
        d = slot_data[slot]
        result[slot] = {
            "activity_types": dict(d["activity_types"].most_common()),
            "rooms":          dict(d["rooms"].most_common()),
            "activities":     dict(d["activities"].most_common()),
        }
    return result


# ── N-gram sequences ──────────────────────────────────────────────────────────

def _ngram_sequences(seq: List[Dict], n: int = 3) -> Dict[str, int]:
    ngrams: Counter = Counter()
    for i in range(len(seq) - n + 1):
        window = seq[i : i + n]
        if len({item["sequence_group"] for item in window}) != 1:
            continue
        ngrams[" → ".join(item["activity_name"] for item in window)] += 1
    return dict(ngrams.most_common(15))


# ── Room usage stats ──────────────────────────────────────────────────────────

def _room_usage(seq: List[Dict]) -> Dict[str, Dict]:
    room_data: Dict[str, Dict] = defaultdict(
        lambda: {"total_duration_min": 0.0, "visit_count": 0, "activity_types": Counter()}
    )
    for item in seq:
        r = item["room"]
        room_data[r]["total_duration_min"] += item["duration_min"]
        room_data[r]["visit_count"] += 1
        room_data[r]["activity_types"][item["activity_type"]] += 1

    return {
        room: {
            "total_duration_min": round(d["total_duration_min"], 1),
            "visit_count":        d["visit_count"],
            "activity_types":     dict(d["activity_types"].most_common()),
        }
        for room, d in sorted(room_data.items(), key=lambda x: -x[1]["total_duration_min"])
    }


# ── Duration by activity type ─────────────────────────────────────────────────

def _avg_duration_by_type(seq: List[Dict]) -> Dict[str, float]:
    type_durations: Dict[str, List[float]] = defaultdict(list)
    for item in seq:
        type_durations[item["activity_type"]].append(item["duration_min"])
    return {
        k: round(sum(v) / len(v), 1)
        for k, v in sorted(type_durations.items(), key=lambda x: -sum(x[1]))
    }


# ── Daily activity timeline (human-readable) ──────────────────────────────────

def _timeline(seq: List[Dict]) -> List[str]:
    return [
        f"{s['start_time']}-{s['end_time']} [{s['time_slot']:10s}] "
        f"{s['activity_name']:12s}  ({s['room']}, {s['duration_min']}min)"
        for s in seq
    ]


# ── Top-level builder ─────────────────────────────────────────────────────────

def build_pattern_report(data: SimulationData) -> Dict:
    """
    Produce a comprehensive pattern report dict.
    Intended to be fed directly to the LLM habit summariser.
    """
    seq = _activity_sequence(data)

    report = {
        "simulation_id":       data.simulation_id,
        "resident_profile":    data.resident_profile,
        "activity_count":      len(seq),
        "event_count":         len(data.events_flat),
        "action_step_count":   len(data.action_steps_flat),
        "timeline":            _timeline(seq),
        "activity_sequence":   seq,  # full machine-readable list
        "transition_matrix":   _transition_matrix(seq),
        "time_slot_patterns":  _time_slot_patterns(seq),
        "common_trigrams":     _ngram_sequences(seq, n=3),
        "common_bigrams":      _ngram_sequences(seq, n=2),
        "room_usage":          _room_usage(seq),
        "avg_duration_by_type": _avg_duration_by_type(seq),
    }
    return report


def save_pattern_report(report: Dict, path: str) -> None:
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

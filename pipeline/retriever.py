"""
Phase 3a – Trajectory Retriever (RAG)
Given the "current activity" at prediction time, retrieves the K most similar
historical trajectory segments and formats them as few-shot examples.

Similarity strategy
───────────────────
A richer query profile captures four signal groups:
    1. Current activity state       (name / type / room / slot / duration)
    2. Recent activity history      (prefix window before the current activity)
    3. Event + trajectory summary   (event types, movement ratio, total distance)
    4. Optional semantic embedding  (serialized context text)

Retrieval can run in three modes:
    • symbolic  – structured scoring only
    • embedding – semantic scoring only (falls back if embeddings unavailable)
    • hybrid    – weighted combination of both

In a multi-day production scenario, these feature vectors would be stored in
a vector database (e.g. Chroma / Qdrant) and the index would be updated
incrementally.  For this single-day demo, the index is built in-memory at
startup and re-queried for every prediction.
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

from openai import OpenAI

import config
from pipeline.data_loader import Activity, Event, SimulationData, get_activity_sequence_group
from pipeline.language_utils import detect_language_from_texts
from pipeline.time_utils import get_time_slot


# ── Feature vocabulary (must be stable across index & query) ─────────────────

_ACTIVITY_TYPES = [
    "运动", "护理", "烹饪", "用餐", "学习", "家务", "休息", "陪伴", "睡眠",
]
_ROOMS = [
    "客厅", "卫生间", "厨房", "餐厅", "次卧", "主卧", "各个房间", "客厅1",
]
_TIME_SLOTS = ["morning", "noon", "afternoon", "evening", "night"]

_SYMBOLIC_COMPONENT_WEIGHTS = {
    "current": 0.38,
    "history": 0.24,
    "events": 0.14,
    "transition": 0.14,
    "trajectory": 0.10,
}


def _encode(activity_type: str, room: str, time_slot: str) -> List[float]:
    vec: List[float] = []
    for at in _ACTIVITY_TYPES:
        vec.append(1.0 if activity_type == at else 0.0)
    for r in _ROOMS:
        vec.append(1.0 if room == r else 0.0)
    for ts in _TIME_SLOTS:
        vec.append(1.0 if time_slot == ts else 0.0)
    return vec


def _cosine(v1: List[float], v2: List[float]) -> float:
    dot   = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _text_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return SequenceMatcher(None, left, right).ratio()


def _numeric_similarity(left: Optional[float], right: Optional[float]) -> float:
    if left is None or right is None:
        return 0.0
    baseline = max(abs(left), abs(right), 1.0)
    return _clamp01(1.0 - abs(left - right) / baseline)


def _set_overlap(left: List[str], right: List[str]) -> float:
    left_set = {item for item in left if item}
    right_set = {item for item in right if item}
    if not left_set or not right_set:
        return 0.0
    union = left_set | right_set
    if not union:
        return 0.0
    return len(left_set & right_set) / len(union)


def _slot_from_time_str(value: str) -> str:
    if not value:
        return ""
    try:
        parsed = datetime.strptime(value, "%H:%M")
    except ValueError:
        return ""
    return get_time_slot(parsed)


def _normalise_history_item(item: Dict) -> Dict:
    return {
        "activity_name": item.get("activity_name", ""),
        "activity_type": item.get("activity_type", ""),
        "room": item.get("room", ""),
        "time_slot": item.get("time_slot") or _slot_from_time_str(item.get("start_time", "")),
        "start_time": item.get("start_time", ""),
        "duration_min": round(_safe_float(item.get("duration_min")), 1),
    }


# ── Index entry schema ────────────────────────────────────────────────────────
# {
#   "activity_id":       str,
#   "activity_name":     str,
#   "activity_type":     str,
#   "room":              str,
#   "time_slot":         str,
#   "start_time":        "HH:MM",
#   "duration_min":      float,
#   "events":            [{"name": str, "event_type": str, "room": str}, ...],
#   "history_window":    [ActivitySummary, ...],
#   "trajectory_summary": {..},
#   "following_seq":     [ActivitySummary (same schema), ...],   # next 3 acts
#   "feature_vector":    List[float],
#   "context_text":      str,
#   "embedding_vector":  Optional[List[float]],
# }


class TrajectoryRetriever:
    """In-memory trajectory index with symbolic / embedding / hybrid retrieval."""

    def __init__(
        self,
        data: SimulationData,
        mode: Optional[str] = None,
        history_window: Optional[int] = None,
    ) -> None:
        self.data = data
        self.mode = (mode or config.RETRIEVAL_MODE).lower()
        if self.mode not in {"symbolic", "embedding", "hybrid"}:
            self.mode = "symbolic"
        self.history_window = max(1, history_window or config.RETRIEVAL_HISTORY_WINDOW)
        self._embedding_client: Optional[OpenAI] = None
        self._embedding_available = False
        self._query_embedding_cache: Dict[str, List[float]] = {}
        self._index: List[Dict] = []
        self._index_by_id: Dict[str, Dict] = {}
        self._build_index()
        self._initialise_embeddings()

    @property
    def effective_mode(self) -> str:
        if self.mode == "symbolic" or not self._embedding_available:
            return "symbolic"
        return self.mode

    @staticmethod
    def _summarise_events(events: List[Event]) -> List[Dict]:
        return [
            {
                "name": ev.name,
                "event_type": ev.event_type,
                "room": ev.room,
                "duration_min": round(ev.duration_minutes, 1),
            }
            for ev in events
        ]

    @staticmethod
    def _summarise_activity(act: Activity) -> Dict:
        return {
            "activity_name": act.name,
            "activity_type": act.activity_type,
            "room": act.room,
            "time_slot": get_time_slot(act.start_time),
            "start_time": act.start_time.strftime("%H:%M"),
            "duration_min": round(act.duration_minutes, 1),
        }

    @staticmethod
    def _summarise_trajectory(act: Activity) -> Dict:
        steps = [step for ev in act.events for step in ev.action_steps]
        if not steps:
            return {
                "step_count": 0,
                "movement_steps": 0,
                "stationary_steps": 0,
                "absent_steps": 0,
                "movement_ratio": 0.0,
                "total_distance": 0.0,
                "rooms_touched": [],
                "rooms_touched_count": 0,
                "dominant_action_type": "",
            }

        rooms_touched: List[str] = []
        room_seen = set()
        movement_steps = 0
        stationary_steps = 0
        absent_steps = 0
        total_distance = 0.0
        action_type_counts: Dict[str, int] = defaultdict(int)

        for step in steps:
            action_type_counts[step.action_type] += 1
            if step.action_type == "movement":
                movement_steps += 1
            elif step.action_type == "stationary":
                stationary_steps += 1
            elif step.action_type == "absent":
                absent_steps += 1

            if step.trajectory:
                total_distance += _safe_float(step.trajectory.total_distance)

            if step.room and step.room not in room_seen:
                room_seen.add(step.room)
                rooms_touched.append(step.room)

        dominant_action_type = ""
        if action_type_counts:
            dominant_action_type = max(action_type_counts.items(), key=lambda item: item[1])[0]

        return {
            "step_count": len(steps),
            "movement_steps": movement_steps,
            "stationary_steps": stationary_steps,
            "absent_steps": absent_steps,
            "movement_ratio": round(movement_steps / len(steps), 3),
            "total_distance": round(total_distance, 2),
            "rooms_touched": rooms_touched,
            "rooms_touched_count": len(rooms_touched),
            "dominant_action_type": dominant_action_type,
        }

    def _serialise_context(self, entry: Dict) -> str:
        lines = []

        history = entry.get("history_window", [])
        if history:
            history_text = " -> ".join(
                f"{item['activity_name']}[{item['room']}/{item['time_slot']}]"
                for item in history
            )
            lines.append(f"最近历史：{history_text}")
        else:
            lines.append("最近历史：（无）")

        lines.append(
            "当前活动："
            f"{entry.get('activity_name', '')}"
            f"[{entry.get('activity_type', '')}]"
            f" @ {entry.get('room', '')}"
            f" / {entry.get('time_slot', '')}"
            f" / {entry.get('duration_min', 0.0)}min"
        )

        event_types = entry.get("event_types", [])
        event_names = entry.get("event_names", [])
        if event_types or event_names:
            lines.append(
                "事件摘要："
                f"types={','.join(event_types) or '无'}; "
                f"names={','.join(event_names[:6]) or '无'}"
            )

        traj = entry.get("trajectory_summary", {})
        lines.append(
            "轨迹摘要："
            f"steps={traj.get('step_count', 0)}, "
            f"movement_ratio={traj.get('movement_ratio', 0.0)}, "
            f"distance={traj.get('total_distance', 0.0)}, "
            f"rooms={','.join(traj.get('rooms_touched', [])) or '无'}"
        )
        return "\n".join(lines)

    def _initialise_embeddings(self) -> None:
        if self.mode not in {"embedding", "hybrid"}:
            return

        api_key = (config.LLM_API_KEY or "").strip()
        if not api_key or api_key == "your-api-key-here":
            print("  [retriever] Embedding mode requested, but LLM_API_KEY is not configured. Falling back to symbolic scoring.")
            return

        try:
            self._embedding_client = OpenAI(
                api_key=config.LLM_API_KEY,
                base_url=config.LLM_API_BASE,
            )
            texts = [entry["context_text"] for entry in self._index]
            response = self._embedding_client.embeddings.create(
                model=config.RETRIEVAL_EMBEDDING_MODEL,
                input=texts,
            )
        except Exception as exc:
            print(f"  [retriever] Embedding index build failed: {exc}. Falling back to symbolic scoring.")
            return

        for entry, item in zip(self._index, response.data):
            entry["embedding_vector"] = item.embedding
        self._embedding_available = True

    def _embed_query_text(self, text: str) -> Optional[List[float]]:
        if not self._embedding_available or not self._embedding_client:
            return None
        cached = self._query_embedding_cache.get(text)
        if cached is not None:
            return cached
        try:
            response = self._embedding_client.embeddings.create(
                model=config.RETRIEVAL_EMBEDDING_MODEL,
                input=[text],
            )
        except Exception as exc:
            print(f"  [retriever] Query embedding failed: {exc}. Using symbolic score only.")
            self._embedding_available = False
            return None
        embedding = response.data[0].embedding
        self._query_embedding_cache[text] = embedding
        return embedding

    # ── Index construction ────────────────────────────────────────────────────

    def _build_index(self) -> None:
        acts = self.data.activities  # sorted by start_time

        for i, act in enumerate(acts):
            activity_summary = self._summarise_activity(act)
            sequence_group = get_activity_sequence_group(act.activity_id, act.start_time)
            ts = activity_summary["time_slot"]
            fvec = _encode(act.activity_type, act.room, ts)
            ev_summaries = self._summarise_events(act.events)
            history_window: List[Dict] = []
            if self.history_window > 0:
                history_items: List[Dict] = []
                for j in range(i - 1, -1, -1):
                    prev = acts[j]
                    if get_activity_sequence_group(prev.activity_id, prev.start_time) != sequence_group:
                        break
                    history_items.append(self._summarise_activity(prev))
                    if len(history_items) >= self.history_window:
                        break
                history_window = list(reversed(history_items))
            trajectory_summary = self._summarise_trajectory(act)

            # Following trajectory: next 3 activities with their events
            following: List[Dict] = []
            for j in range(i + 1, len(acts)):
                f_act = acts[j]
                if get_activity_sequence_group(f_act.activity_id, f_act.start_time) != sequence_group:
                    break
                f_summary = self._summarise_activity(f_act)
                f_evs = self._summarise_events(f_act.events)
                following.append({
                    **f_summary,
                    "events":         f_evs,
                })
                if len(following) >= 3:
                    break

            entry = {
                "activity_id": act.activity_id,
                "sequence_group": sequence_group,
                **activity_summary,
                "events": ev_summaries,
                "event_names": [ev["name"] for ev in ev_summaries],
                "event_types": list(dict.fromkeys(ev["event_type"] for ev in ev_summaries)),
                "history_window": history_window,
                "previous_activity": history_window[-1] if history_window else None,
                "trajectory_summary": trajectory_summary,
                "following_seq": following,
                "feature_vector": fvec,
                "context_text": "",
                "embedding_vector": None,
            }
            entry["context_text"] = self._serialise_context(entry)
            self._index.append(entry)
            self._index_by_id[act.activity_id] = entry

    def _build_query_profile(
        self,
        activity_name: str,
        activity_type: str,
        room: str,
        time_slot: str,
        query_activity_id: Optional[str] = None,
        recent_history: Optional[List[Dict]] = None,
        duration_min: Optional[float] = None,
        events: Optional[List[Dict]] = None,
    ) -> Dict:
        base = self._index_by_id.get(query_activity_id, {}) if query_activity_id else {}
        if query_activity_id and base:
            history_items = base.get("history_window", [])
        else:
            history_items = recent_history if recent_history is not None else base.get("history_window", [])
        history_window = [
            _normalise_history_item(item)
            for item in history_items[-self.history_window:]
        ]

        event_summaries = events if events is not None else base.get("events", [])
        event_summaries = [
            {
                "name": item.get("name", item.get("event_name", "")),
                "event_type": item.get("event_type", ""),
                "room": item.get("room", ""),
                "duration_min": round(_safe_float(item.get("duration_min")), 1),
            }
            for item in event_summaries
        ]

        query = {
            "activity_id": query_activity_id or "",
            "sequence_group": base.get(
                "sequence_group",
                get_activity_sequence_group(query_activity_id or ""),
            ),
            "activity_name": activity_name or base.get("activity_name", ""),
            "activity_type": activity_type or base.get("activity_type", ""),
            "room": room or base.get("room", ""),
            "time_slot": time_slot or base.get("time_slot", ""),
            "start_time": base.get("start_time", ""),
            "duration_min": round(
                _safe_float(duration_min, base.get("duration_min", 0.0)),
                1,
            ),
            "events": event_summaries,
            "event_names": [item["name"] for item in event_summaries if item["name"]],
            "event_types": list(
                dict.fromkeys(item["event_type"] for item in event_summaries if item["event_type"])
            ),
            "history_window": history_window,
            "previous_activity": history_window[-1] if history_window else None,
            "trajectory_summary": base.get("trajectory_summary", {}),
            "feature_vector": _encode(activity_type, room, time_slot),
            "following_seq": [],
            "embedding_vector": None,
        }
        query["context_text"] = self._serialise_context(query)
        return query

    @staticmethod
    def _score_history(query_history: List[Dict], candidate_history: List[Dict]) -> float:
        if not query_history or not candidate_history:
            return 0.0
        pair_count = min(len(query_history), len(candidate_history))
        if pair_count == 0:
            return 0.0

        total = 0.0
        total_weight = 0.0
        for idx in range(1, pair_count + 1):
            query_item = query_history[-idx]
            candidate_item = candidate_history[-idx]
            item_score = (
                0.42 * _text_similarity(query_item["activity_name"], candidate_item["activity_name"])
                + 0.24 * float(query_item["activity_type"] == candidate_item["activity_type"])
                + 0.20 * float(query_item["room"] == candidate_item["room"])
                + 0.14 * float(query_item["time_slot"] == candidate_item["time_slot"])
            )
            weight = pair_count - idx + 1
            total += weight * item_score
            total_weight += weight

        coverage = pair_count / max(len(query_history), len(candidate_history))
        if total_weight == 0:
            return 0.0
        return (total / total_weight) * coverage

    @staticmethod
    def _score_transition(query: Dict, candidate: Dict) -> float:
        query_prev = query.get("previous_activity")
        candidate_prev = candidate.get("previous_activity")
        if not query_prev or not candidate_prev:
            return 0.0

        query_room_change = query_prev.get("room") != query.get("room")
        candidate_room_change = candidate_prev.get("room") != candidate.get("room")

        return (
            0.40 * _text_similarity(query_prev.get("activity_name", ""), candidate_prev.get("activity_name", ""))
            + 0.25 * float(query_prev.get("activity_type") == candidate_prev.get("activity_type"))
            + 0.20 * float(query_prev.get("room") == candidate_prev.get("room"))
            + 0.15 * float(query_room_change == candidate_room_change)
        )

    @staticmethod
    def _score_events(query: Dict, candidate: Dict) -> float:
        return (
            0.60 * _set_overlap(query.get("event_types", []), candidate.get("event_types", []))
            + 0.40 * _set_overlap(query.get("event_names", []), candidate.get("event_names", []))
        )

    @staticmethod
    def _score_trajectory(query: Dict, candidate: Dict) -> float:
        query_traj = query.get("trajectory_summary", {})
        candidate_traj = candidate.get("trajectory_summary", {})
        if not query_traj and not candidate_traj:
            return 0.0

        return (
            0.35 * _numeric_similarity(
                _safe_float(query_traj.get("total_distance")),
                _safe_float(candidate_traj.get("total_distance")),
            )
            + 0.30 * _numeric_similarity(
                _safe_float(query_traj.get("movement_ratio")),
                _safe_float(candidate_traj.get("movement_ratio")),
            )
            + 0.20 * _numeric_similarity(
                _safe_float(query_traj.get("rooms_touched_count")),
                _safe_float(candidate_traj.get("rooms_touched_count")),
            )
            + 0.15 * float(
                query_traj.get("dominant_action_type")
                and query_traj.get("dominant_action_type") == candidate_traj.get("dominant_action_type")
            )
        )

    def _score_symbolic(self, query: Dict, candidate: Dict) -> Tuple[float, Dict[str, float]]:
        current_score = (
            0.34 * _text_similarity(query["activity_name"], candidate["activity_name"])
            + 0.22 * float(query["activity_type"] == candidate["activity_type"])
            + 0.16 * float(query["room"] == candidate["room"])
            + 0.10 * float(query["time_slot"] == candidate["time_slot"])
            + 0.18 * _numeric_similarity(
                _safe_float(query.get("duration_min")),
                _safe_float(candidate.get("duration_min")),
            )
        )
        history_score = self._score_history(query.get("history_window", []), candidate.get("history_window", []))
        event_score = self._score_events(query, candidate)
        transition_score = self._score_transition(query, candidate)
        trajectory_score = self._score_trajectory(query, candidate)

        weighted = (
            _SYMBOLIC_COMPONENT_WEIGHTS["current"] * current_score
            + _SYMBOLIC_COMPONENT_WEIGHTS["history"] * history_score
            + _SYMBOLIC_COMPONENT_WEIGHTS["events"] * event_score
            + _SYMBOLIC_COMPONENT_WEIGHTS["transition"] * transition_score
            + _SYMBOLIC_COMPONENT_WEIGHTS["trajectory"] * trajectory_score
        )

        bonus = 0.0
        if candidate["activity_name"] == query["activity_name"]:
            bonus += 0.10
        if candidate["time_slot"] == query["time_slot"]:
            bonus += 0.04
        if candidate["room"] == query["room"]:
            bonus += 0.03

        score = _clamp01(weighted + bonus)
        return score, {
            "current": round(current_score, 4),
            "history": round(history_score, 4),
            "events": round(event_score, 4),
            "transition": round(transition_score, 4),
            "trajectory": round(trajectory_score, 4),
            "bonus": round(bonus, 4),
            "symbolic": round(score, 4),
        }

    def _score_embedding(self, query_embedding: Optional[List[float]], candidate: Dict) -> Optional[float]:
        candidate_embedding = candidate.get("embedding_vector")
        if query_embedding is None or candidate_embedding is None:
            return None
        cosine = _cosine(query_embedding, candidate_embedding)
        return _clamp01((cosine + 1.0) / 2.0)

    def _combine_scores(self, symbolic_score: float, embedding_score: Optional[float]) -> float:
        if self.effective_mode == "symbolic" or embedding_score is None:
            return symbolic_score
        if self.mode == "embedding":
            return embedding_score

        symbolic_weight = max(config.RETRIEVAL_SYMBOLIC_WEIGHT, 0.0)
        embedding_weight = max(config.RETRIEVAL_EMBEDDING_WEIGHT, 0.0)
        total = symbolic_weight + embedding_weight
        if total == 0:
            return symbolic_score
        return (
            symbolic_weight * symbolic_score + embedding_weight * embedding_score
        ) / total

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        activity_name: str,
        activity_type: str,
        room: str,
        time_slot: str,
        top_k: int = 3,
        query_activity_id: Optional[str] = None,
        recent_history: Optional[List[Dict]] = None,
        duration_min: Optional[float] = None,
        events: Optional[List[Dict]] = None,
        exclude_activity_id: Optional[str] = None,
    ) -> List[Dict]:
        """
        Return the top-K index entries most similar to the query activity.
        `exclude_activity_id` prevents the query point itself from being returned.
        """
        query = self._build_query_profile(
            activity_name=activity_name,
            activity_type=activity_type,
            room=room,
            time_slot=time_slot,
            query_activity_id=query_activity_id,
            recent_history=recent_history,
            duration_min=duration_min,
            events=events,
        )
        query_embedding = None
        if self.effective_mode in {"embedding", "hybrid"}:
            query_embedding = self._embed_query_text(query["context_text"])

        scored: List[tuple[float, Dict]] = []

        for entry in self._index:
            if entry["activity_id"] == exclude_activity_id:
                continue

            symbolic_score, breakdown = self._score_symbolic(query, entry)
            embedding_score = self._score_embedding(query_embedding, entry)
            final_score = self._combine_scores(symbolic_score, embedding_score)

            result = {
                **entry,
                "retrieval_score": round(final_score, 4),
                "retrieval_mode": self.effective_mode,
                "score_breakdown": {
                    **breakdown,
                    "embedding": round(embedding_score, 4) if embedding_score is not None else None,
                    "final": round(final_score, 4),
                },
            }
            scored.append((final_score, result))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in scored[:top_k]]

    # ── Text formatter ────────────────────────────────────────────────────────

    @staticmethod
    def format_examples_text(examples: List[Dict]) -> str:
        """
        Serialise retrieved examples into a compact, ready-to-inject text block.
        """
        source_language = detect_language_from_texts(
            [
                ex.get("activity_name", "")
                for ex in examples
            ] + [
                ex.get("room", "")
                for ex in examples
            ]
        )

        if source_language == "zh":
            lines: list[str] = ["## 历史相似轨迹样例（Few-shots RAG）"]
            example_label = "样例"
            trigger_prefix = "触发活动"
            history_prefix = "此前上下文"
            events_prefix = "包含子事件"
            trajectory_prefix = "轨迹摘要"
            following_prefix = "后续行为序列："
            end_of_day_text = "后续行为序列：（当日活动已结束）"
        else:
            lines = ["## Similar Historical Trajectory Examples (Few-shot RAG)"]
            example_label = "Example"
            trigger_prefix = "Trigger activity"
            history_prefix = "Prior context"
            events_prefix = "Included sub-events"
            trajectory_prefix = "Trajectory summary"
            following_prefix = "Following activity sequence:"
            end_of_day_text = "Following activity sequence: (end of day)"

        for idx, ex in enumerate(examples, start=1):
            lines.append(f"\n### {example_label} {idx}")
            if source_language == "zh":
                lines.append(
                    f"{trigger_prefix}：{ex['activity_name']}（{ex['room']}，"
                    f"{ex['time_slot']}，约 {ex['duration_min']} 分钟）"
                )
            else:
                lines.append(
                    f"{trigger_prefix}: {ex['activity_name']} "
                    f"({ex['room']}, {ex['time_slot']}, about {ex['duration_min']} min)"
                )
            if ex.get("history_window"):
                history_text = " -> ".join(
                    f"{item['activity_name']}[{item['room']}]"
                    for item in ex["history_window"]
                )
                if source_language == "zh":
                    lines.append(f"{history_prefix}：{history_text}")
                else:
                    lines.append(f"{history_prefix}: {history_text}")
            if ex["events"]:
                ev_str = " / ".join(
                    f"{e['name']}[{e['event_type']}]" for e in ex["events"]
                )
                if source_language == "zh":
                    lines.append(f"{events_prefix}：{ev_str}")
                else:
                    lines.append(f"{events_prefix}: {ev_str}")

            traj = ex.get("trajectory_summary", {})
            if traj.get("step_count"):
                if source_language == "zh":
                    lines.append(
                        f"{trajectory_prefix}："
                        f"动作步数 {traj['step_count']}，"
                        f"移动比例 {traj.get('movement_ratio', 0.0):.2f}，"
                        f"总位移 {traj.get('total_distance', 0.0):.1f}"
                    )
                else:
                    lines.append(
                        f"{trajectory_prefix}: "
                        f"steps {traj['step_count']}, "
                        f"movement ratio {traj.get('movement_ratio', 0.0):.2f}, "
                        f"total distance {traj.get('total_distance', 0.0):.1f}"
                    )

            if ex["following_seq"]:
                lines.append(following_prefix)
                for rank, fa in enumerate(ex["following_seq"], start=1):
                    ev_names = " → ".join(e["name"] for e in fa.get("events", []))
                    ev_part  = f"  -> {ev_names}" if ev_names else ""
                    if source_language == "zh":
                        lines.append(
                            f"  {rank}. [{fa['time_slot']}] {fa['start_time']}  "
                            f"{fa['activity_name']}（{fa['room']}，{fa['duration_min']} 分钟）"
                        )
                    else:
                        lines.append(
                            f"  {rank}. [{fa['time_slot']}] {fa['start_time']}  "
                            f"{fa['activity_name']} ({fa['room']}, {fa['duration_min']} min)"
                        )
                    if ev_part:
                        lines.append(ev_part)
            else:
                lines.append(end_of_day_text)

        return "\n".join(lines)

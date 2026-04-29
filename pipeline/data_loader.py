"""
Phase 0 – Data Loading
Parses the raw JSON simulation file into typed Python dataclasses.

JSON hierarchy:
  activity_plans  (16 per day)
      └─ events   (≈3 per activity)
              └─ action_steps  (≈3 per event)
                      └─ trajectories  (x/y point cloud per step)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_dt(s: str) -> datetime:
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"Cannot parse datetime string: {s!r}")


def _duration_minutes(start: datetime, end: datetime) -> float:
    return (end - start).total_seconds() / 60.0


def _parse_activity_room(activity_raw: Dict) -> str:
    """Resolve the activity room from either `room` or a `rooms` list."""
    room = activity_raw.get("room")
    if isinstance(room, str) and room.strip():
        return room.strip()

    rooms = activity_raw.get("rooms") or []
    if isinstance(rooms, list):
        normalised = [str(item).strip() for item in rooms if str(item).strip()]
        if normalised:
            return normalised[-1]

    return ""


def get_activity_sequence_group(
    activity_id: str,
    start_time: Optional[datetime] = None,
) -> str:
    """Resolve the logical day/session key used for within-day sequence analysis."""
    prefix, separator, _ = activity_id.partition(":activity:")
    if separator:
        return prefix
    if start_time is not None:
        return start_time.date().isoformat()
    return ""


# ── Dataclasses ───────────────────────────────────────────────────────────────

@dataclass
class TrajectoryPoint:
    x: float
    y: float
    timestamp: datetime


@dataclass
class TrajectorySegment:
    """Coordinate point-cloud for one action_step."""
    trajectory_id: str
    action_step_id: str
    points: List[TrajectoryPoint]
    total_distance: float
    duration: float           # seconds


@dataclass
class ActionStep:
    action_step_id: str
    event_id: str
    name: str
    start_time: datetime
    end_time: datetime
    room: str
    action_type: str          # "movement" | "stationary" | "absent"
    description: str
    person_state: str
    # movement fields
    start_position: Optional[Dict] = None   # {x, y}
    end_position:   Optional[Dict] = None
    # stationary fields
    center_position: Optional[Dict] = None  # {x, y}
    fluctuation_radius: Optional[float] = None
    # linked trajectory
    trajectory: Optional[TrajectorySegment] = None

    @property
    def duration_minutes(self) -> float:
        return _duration_minutes(self.start_time, self.end_time)


@dataclass
class Event:
    event_id: str
    activity_id: str
    name: str
    start_time: datetime
    end_time: datetime
    room: str
    event_type: str
    description: str
    purpose: str
    related_objects: List[str] = field(default_factory=list)
    action_steps: List[ActionStep] = field(default_factory=list)

    @property
    def duration_minutes(self) -> float:
        return _duration_minutes(self.start_time, self.end_time)


@dataclass
class Activity:
    activity_id: str
    name: str
    start_time: datetime
    end_time: datetime
    room: str
    activity_type: str
    description: str
    purpose: str
    related_objects: List[str] = field(default_factory=list)
    events: List[Event] = field(default_factory=list)

    @property
    def duration_minutes(self) -> float:
        return _duration_minutes(self.start_time, self.end_time)


@dataclass
class SimulationData:
    simulation_id: str
    resident_profile: str
    house_layout: str
    activities: List[Activity]           # sorted by start_time
    # flat lookups
    events_flat: List[Event] = field(default_factory=list)
    action_steps_flat: List[ActionStep] = field(default_factory=list)
    trajectories_flat: List[TrajectorySegment] = field(default_factory=list)


def get_same_group_history(activities: List[Activity], query_index: int) -> List[Activity]:
    """Return only the activities before query_index that belong to the same day/session."""
    if query_index <= 0 or query_index >= len(activities):
        return []

    query_activity = activities[query_index]
    query_group = get_activity_sequence_group(
        query_activity.activity_id,
        query_activity.start_time,
    )

    start_index = query_index
    for i in range(query_index - 1, -1, -1):
        activity = activities[i]
        if get_activity_sequence_group(activity.activity_id, activity.start_time) != query_group:
            break
        start_index = i

    return activities[start_index:query_index]


def get_same_group_future(
    activities: List[Activity],
    start_index: int,
    max_steps: Optional[int] = None,
) -> List[Activity]:
    """Return only the future activities from start_index that stay in the same day/session."""
    if start_index < 0 or start_index >= len(activities):
        return []

    start_activity = activities[start_index]
    start_group = get_activity_sequence_group(
        start_activity.activity_id,
        start_activity.start_time,
    )

    future: List[Activity] = []
    for activity in activities[start_index:]:
        if get_activity_sequence_group(activity.activity_id, activity.start_time) != start_group:
            break
        future.append(activity)
        if max_steps is not None and len(future) >= max_steps:
            break

    return future


def _natural_sort_key(path: Path) -> List[object]:
    """Sort filenames like day2.json before day10.json."""
    parts = re.split(r"(\d+)", path.stem)
    key: List[object] = []
    for part in parts:
        if part.isdigit():
            key.append(int(part))
        elif part:
            key.append(part.lower())
    return key


def discover_simulation_files(input_path: str | Path) -> List[Path]:
    """Resolve a file or a dataset directory into a sorted list of JSON files."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Data path not found: {path}")

    if path.is_file():
        if path.suffix.lower() != ".json":
            raise ValueError(f"Expected a JSON file, got: {path}")
        return [path]

    files = sorted(
        [child for child in path.iterdir() if child.is_file() and child.suffix.lower() == ".json"],
        key=_natural_sort_key,
    )
    if not files:
        raise FileNotFoundError(
            f"No JSON files found directly under dataset directory: {path}"
        )
    return files


def _prefix_simulation_ids(data: SimulationData, prefix: str) -> SimulationData:
    """Prefix all IDs so that multiple day files can be merged safely."""
    activity_ids: Dict[str, str] = {}
    event_ids: Dict[str, str] = {}
    action_step_ids: Dict[str, str] = {}

    for act in data.activities:
        old_id = act.activity_id
        new_id = f"{prefix}:activity:{old_id}"
        activity_ids[old_id] = new_id
        act.activity_id = new_id

    for ev in data.events_flat:
        old_id = ev.event_id
        new_id = f"{prefix}:event:{old_id}"
        event_ids[old_id] = new_id
        ev.event_id = new_id
        ev.activity_id = activity_ids.get(ev.activity_id, ev.activity_id)

    for step in data.action_steps_flat:
        old_id = step.action_step_id
        new_id = f"{prefix}:step:{old_id}"
        action_step_ids[old_id] = new_id
        step.action_step_id = new_id
        step.event_id = event_ids.get(step.event_id, step.event_id)

    for segment in data.trajectories_flat:
        segment.trajectory_id = f"{prefix}:trajectory:{segment.trajectory_id}"
        segment.action_step_id = action_step_ids.get(segment.action_step_id, segment.action_step_id)

    data.simulation_id = f"{prefix}:{data.simulation_id}"
    return data


def _merge_simulations(dataset_name: str, files: List[Path]) -> SimulationData:
    """Merge multiple day JSON files while preserving per-file chronological order."""
    activities: List[Activity] = []
    events_flat: List[Event] = []
    action_steps_flat: List[ActionStep] = []
    trajectories_flat: List[TrajectorySegment] = []
    resident_profile = ""
    house_layout = ""

    for file_path in files:
        simulation = load_simulation(file_path)
        simulation = _prefix_simulation_ids(simulation, file_path.stem)

        if simulation.resident_profile and not resident_profile:
            resident_profile = simulation.resident_profile
        if simulation.house_layout and not house_layout:
            house_layout = simulation.house_layout

        activities.extend(simulation.activities)
        events_flat.extend(simulation.events_flat)
        action_steps_flat.extend(simulation.action_steps_flat)
        trajectories_flat.extend(simulation.trajectories_flat)

    return SimulationData(
        simulation_id=f"merged::{dataset_name}",
        resident_profile=resident_profile,
        house_layout=house_layout,
        activities=activities,
        events_flat=events_flat,
        action_steps_flat=action_steps_flat,
        trajectories_flat=trajectories_flat,
    )


# ── Parser ────────────────────────────────────────────────────────────────────

def load_simulation(filepath: str | Path) -> SimulationData:
    """Load and parse a simulation JSON file into a SimulationData object."""
    with open(filepath, encoding="utf-8") as f:
        raw: dict = json.load(f)

    # ── Step 1: parse trajectories (keyed by action_step_id) ─────────────────
    traj_by_step: Dict[str, TrajectorySegment] = {}
    for t in raw.get("trajectories", []):
        points = [
            TrajectoryPoint(
                x=p["x"],
                y=p["y"],
                timestamp=_parse_dt(p["timestamp"]),
            )
            for p in t.get("points", [])
        ]
        seg = TrajectorySegment(
            trajectory_id=t["trajectory_id"],
            action_step_id=t["action_step_id"],
            points=points,
            total_distance=t.get("total_distance", 0.0),
            duration=t.get("duration", 0.0),
        )
        traj_by_step[seg.action_step_id] = seg

    # ── Step 2: parse action_steps (keyed by action_step_id) ─────────────────
    steps_by_id: Dict[str, ActionStep] = {}
    for s in raw.get("action_steps", []):
        mv = s.get("movement_detail") or {}
        st = s.get("stationary_detail") or {}
        step = ActionStep(
            action_step_id=s["action_step_id"],
            event_id=s["event_id"],
            name=s["action_step_name"],
            start_time=_parse_dt(s["start_time"]),
            end_time=_parse_dt(s["end_time"]),
            room=s["room"],
            action_type=s["action_type"],
            description=s["description"],
            person_state=s.get("person_state", ""),
            start_position=mv.get("start_position"),
            end_position=mv.get("end_position"),
            center_position=st.get("center_position"),
            fluctuation_radius=st.get("fluctuation_radius"),
            trajectory=traj_by_step.get(s["action_step_id"]),
        )
        steps_by_id[step.action_step_id] = step

    # ── Step 3: parse events, attach action_steps ─────────────────────────────
    events_by_id: Dict[str, Event] = {}
    for e in raw.get("events", []):
        ev = Event(
            event_id=e["event_id"],
            activity_id=e["activity_id"],
            name=e["event_name"],
            start_time=_parse_dt(e["start_time"]),
            end_time=_parse_dt(e["end_time"]),
            room=e["room"],
            event_type=e["event_type"],
            description=e["description"],
            purpose=e.get("purpose", ""),
            related_objects=e.get("related_objects", []),
        )
        events_by_id[ev.event_id] = ev

    # attach action_steps to their parent events
    for step in steps_by_id.values():
        if step.event_id in events_by_id:
            events_by_id[step.event_id].action_steps.append(step)
    for ev in events_by_id.values():
        ev.action_steps.sort(key=lambda s: s.start_time)

    # ── Step 4: parse activities, attach events ───────────────────────────────
    activities: List[Activity] = []
    for a in raw.get("activity_plans", []):
        act = Activity(
            activity_id=a["activity_id"],
            name=a["activity_name"],
            start_time=_parse_dt(a["start_time"]),
            end_time=_parse_dt(a["end_time"]),
            room=_parse_activity_room(a),
            activity_type=a["activity_type"],
            description=a["description"],
            purpose=a.get("purpose", ""),
            related_objects=a.get("related_objects", []),
        )
        activities.append(act)

    # attach events to their parent activities
    events_by_activity: Dict[str, List[Event]] = {}
    for ev in events_by_id.values():
        events_by_activity.setdefault(ev.activity_id, []).append(ev)
    for act in activities:
        act.events = sorted(
            events_by_activity.get(act.activity_id, []),
            key=lambda e: e.start_time,
        )
        if not act.room and act.events:
            act.room = act.events[-1].room

    activities.sort(key=lambda a: a.start_time)

    return SimulationData(
        simulation_id=raw["simulation_id"],
        resident_profile=raw.get("resident_profile", ""),
        house_layout=raw.get("house_layout", ""),
        activities=activities,
        events_flat=sorted(events_by_id.values(), key=lambda e: e.start_time),
        action_steps_flat=sorted(steps_by_id.values(), key=lambda s: s.start_time),
        trajectories_flat=list(traj_by_step.values()),
    )


def load_dataset(input_path: str | Path) -> SimulationData:
    """Load either a single JSON file or a dataset directory containing multiple day JSON files."""
    path = Path(input_path)
    files = discover_simulation_files(path)
    if len(files) == 1:
        return load_simulation(files[0])
    return _merge_simulations(path.name, files)

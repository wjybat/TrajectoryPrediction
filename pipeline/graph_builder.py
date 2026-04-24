"""
Phase 1a – Graph Building
Represents the activity/event sequence as a directed graph (NetworkX).
Equivalent Cypher queries are documented beside each query function so that
this module can be ported to Neo4j when the dataset spans multiple days.

Graph schema
────────────
Nodes (type="activity"):
  id, name, room, activity_type, time_slot,
  start_time (ISO), end_time (ISO), duration_minutes

Nodes (type="event"):
  id, name, activity_id, room, event_type, time_slot,
  start_time (ISO), end_time (ISO), duration_minutes

Edges:
  NEXT             – activity_i → activity_i+1  (temporal)
  NEXT_IN_ACTIVITY – event_i → event_i+1        (within same activity)
  NEXT_ACTIVITY    – last_event_of_act_i → first_event_of_act_i+1
  PART_OF          – event → its parent activity (hierarchical)
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional

import networkx as nx

from pipeline.data_loader import Activity, Event, SimulationData


# ── Utilities ─────────────────────────────────────────────────────────────────

def get_time_slot(dt: datetime) -> str:
    """Map a datetime to a named time-slot string."""
    h = dt.hour
    if 5 <= h < 11:
        return "morning"
    if 11 <= h < 14:
        return "noon"
    if 14 <= h < 18:
        return "afternoon"
    if 18 <= h < 22:
        return "evening"
    return "night"


# ── Graph builders ────────────────────────────────────────────────────────────

def build_activity_graph(data: SimulationData) -> nx.DiGraph:
    """
    Build a directed graph of *activity-level* transitions.

    Equivalent Cypher (Neo4j):
        CREATE (a:Activity {id: $id, name: $name, room: $room, ...})
        ...
        MATCH (a:Activity), (b:Activity)
        WHERE a.end_time = b.start_time   // consecutive
        CREATE (a)-[:NEXT]->(b)
    """
    G = nx.DiGraph()
    acts = data.activities  # already sorted by start_time

    for act in acts:
        G.add_node(
            act.activity_id,
            node_type="activity",
            name=act.name,
            room=act.room,
            activity_type=act.activity_type,
            time_slot=get_time_slot(act.start_time),
            start_time=act.start_time.isoformat(),
            end_time=act.end_time.isoformat(),
            duration_minutes=round(act.duration_minutes, 1),
            description=act.description,
            purpose=act.purpose,
        )

    for i in range(len(acts) - 1):
        G.add_edge(
            acts[i].activity_id,
            acts[i + 1].activity_id,
            relation="NEXT",
            gap_seconds=(acts[i + 1].start_time - acts[i].end_time).total_seconds(),
        )

    return G


def build_event_graph(data: SimulationData) -> nx.DiGraph:
    """
    Build a directed graph of *event-level* transitions (finer granularity).

    Equivalent Cypher (Neo4j):
        MATCH (e1:Event)-[:NEXT_IN_ACTIVITY]->(e2:Event)  // within activity
        MATCH (e1:Event)-[:NEXT_ACTIVITY]->(e2:Event)      // across activities
        MATCH (e:Event)-[:PART_OF]->(a:Activity)           // hierarchy
    """
    G = nx.DiGraph()

    # Group events by activity
    events_by_activity: Dict[str, List[Event]] = defaultdict(list)
    for ev in data.events_flat:
        events_by_activity[ev.activity_id].append(ev)

    # Add event nodes and intra-activity edges
    for act_id, evs in events_by_activity.items():
        evs_sorted = sorted(evs, key=lambda e: e.start_time)
        for ev in evs_sorted:
            G.add_node(
                ev.event_id,
                node_type="event",
                name=ev.name,
                activity_id=ev.activity_id,
                room=ev.room,
                event_type=ev.event_type,
                time_slot=get_time_slot(ev.start_time),
                start_time=ev.start_time.isoformat(),
                end_time=ev.end_time.isoformat(),
                duration_minutes=round(ev.duration_minutes, 1),
                description=ev.description,
            )
        for i in range(len(evs_sorted) - 1):
            G.add_edge(
                evs_sorted[i].event_id,
                evs_sorted[i + 1].event_id,
                relation="NEXT_IN_ACTIVITY",
            )

    # Add inter-activity edges: last_event(act_i) → first_event(act_i+1)
    acts = data.activities
    for i in range(len(acts) - 1):
        curr_evs = sorted(events_by_activity.get(acts[i].activity_id, []),     key=lambda e: e.start_time)
        next_evs = sorted(events_by_activity.get(acts[i + 1].activity_id, []), key=lambda e: e.start_time)
        if curr_evs and next_evs:
            G.add_edge(
                curr_evs[-1].event_id,
                next_evs[0].event_id,
                relation="NEXT_ACTIVITY",
            )

    return G


def build_full_graph(data: SimulationData) -> nx.DiGraph:
    """
    Combined graph with both activity nodes, event nodes, and PART_OF edges.
    Useful for hierarchical reasoning and graph visualisation.
    """
    G = build_activity_graph(data)
    G.update(build_event_graph(data))

    # Add PART_OF edges: event → parent activity
    for ev in data.events_flat:
        if ev.event_id in G and ev.activity_id in G:
            G.add_edge(ev.event_id, ev.activity_id, relation="PART_OF")

    return G


# ── Query helpers (NetworkX equivalents of Cypher) ────────────────────────────

def query_successors(G: nx.DiGraph, node_id: str, depth: int = 3) -> List[str]:
    """
    BFS up to `depth` hops from node_id, following forward edges.

    Equivalent Cypher:
        MATCH (n {id: $node_id})-[:NEXT*1..3]->(m)
        RETURN m.id
    """
    results: List[str] = []
    frontier = [node_id]
    visited = {node_id}
    for _ in range(depth):
        next_frontier = []
        for n in frontier:
            for succ in G.successors(n):
                if succ not in visited:
                    results.append(succ)
                    visited.add(succ)
                    next_frontier.append(succ)
        frontier = next_frontier
    return results


def query_activities_by_room(G: nx.DiGraph, room: str) -> List[dict]:
    """
    Return all activity nodes located in the given room.

    Equivalent Cypher:
        MATCH (a:Activity {room: $room}) RETURN a
    """
    return [
        {**G.nodes[n], "id": n}
        for n in G.nodes
        if G.nodes[n].get("node_type") == "activity"
        and G.nodes[n].get("room") == room
    ]


def query_activities_by_time_slot(G: nx.DiGraph, time_slot: str) -> List[dict]:
    """
    Return all activity nodes that occur in the given time slot.

    Equivalent Cypher:
        MATCH (a:Activity {time_slot: $time_slot}) RETURN a
    """
    return [
        {**G.nodes[n], "id": n}
        for n in G.nodes
        if G.nodes[n].get("node_type") == "activity"
        and G.nodes[n].get("time_slot") == time_slot
    ]


def query_common_successor_patterns(
    G: nx.DiGraph,
    activity_name: str,
    top_k: int = 5,
) -> List[dict]:
    """
    Given an activity name, find what activities most commonly follow it.

    Equivalent Cypher:
        MATCH (a:Activity {name: $name})-[:NEXT]->(b:Activity)
        RETURN b.name, b.room, b.activity_type
        ORDER BY b.start_time
    """
    results = []
    for n in G.nodes:
        if G.nodes[n].get("name") == activity_name:
            for succ in G.successors(n):
                nd = G.nodes[succ]
                if nd.get("node_type") == "activity":
                    results.append({
                        "name":          nd.get("name"),
                        "room":          nd.get("room"),
                        "activity_type": nd.get("activity_type"),
                        "time_slot":     nd.get("time_slot"),
                        "duration_minutes": nd.get("duration_minutes"),
                    })
    return results[:top_k]

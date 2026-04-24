"""
Phase 2 – LLM Habit Summarisation
Takes the statistical pattern report from Phase 1 and asks an LLM to produce
a structured, natural-language habit profile.

The profile is cached as JSON so it is generated only once per resident and
reused across many prediction requests.

Output schema (JSON):
{
  "simulation_id": str,
  "overall_description": str,
  "morning_habits":   [str, ...],
  "noon_habits":      [str, ...],
  "afternoon_habits": [str, ...],
  "evening_habits":   [str, ...],
  "night_habits":     [str, ...],
  "common_sequences": [str, ...],
  "room_preferences": {room: description, ...},
  "activity_type_summary": {type: description, ...}
}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from openai import OpenAI

import config
from pipeline.language_utils import detect_language_from_texts

# ── Prompts ───────────────────────────────────────────────────────────────────

_PROMPT_VERSION = 2


def _infer_source_language(report: Dict) -> str:
        texts = [report.get("resident_profile", "")]
        for item in report.get("activity_sequence", []):
                texts.extend([
                        item.get("activity_name", ""),
                        item.get("activity_type", ""),
                        item.get("room", ""),
                ])
        return detect_language_from_texts(texts)


def _build_system_prompt(source_language: str) -> str:
        if source_language == "zh":
                return """\
你是一位专业的居家行为模式分析师。
给定一份居家生活轨迹的统计摘要，请总结该用户的日常行为习惯，生成结构化的习惯画像。

请遵守以下规则：
1. 自由文本描述使用中文。
2. 但凡引用输入中已有的活动名称、房间名称、活动类型标签时，必须保留原始字符串，不要把英文翻译成中文，也不要改写已有标签。
3. 输出必须是合法 JSON，且只包含下列字段：
{
    "overall_description": "2-3句话描述整体生活方式",
    "morning_habits": ["..."],
    "noon_habits": ["..."],
    "afternoon_habits": ["..."],
    "evening_habits": ["..."],
    "night_habits": ["..."],
    "common_sequences": ["..."],
    "room_preferences": {"房间名": "..."},
    "activity_type_summary": {"活动类型": "..."}
}

每个列表至少 1 条、最多 5 条。描述要简洁具体，不要泛泛而谈。\
"""

        return """\
You are an expert analyst of in-home behavior patterns.
Given a statistical summary of a resident's daily trajectory, generate a structured habit profile.

Follow these rules:
1. Write all free-text descriptions in English.
2. Whenever you mention an activity name, room name, or activity type label that already appears in the input data, preserve the original string exactly. Do not translate English labels into Chinese or Chinese labels into English.
3. Output must be valid JSON and contain exactly these fields:
{
    "overall_description": "2-3 sentences describing the overall lifestyle",
    "morning_habits": ["..."],
    "noon_habits": ["..."],
    "afternoon_habits": ["..."],
    "evening_habits": ["..."],
    "night_habits": ["..."],
    "common_sequences": ["..."],
    "room_preferences": {"room label": "..."},
    "activity_type_summary": {"activity type label": "..."}
}

Each list must contain 1 to 5 items. Be concise, specific, and pattern-focused.\
"""


# ── Prompt formatting ─────────────────────────────────────────────────────────

def _format_pattern_for_prompt(report: Dict, source_language: str) -> str:
    """Convert the pattern report dict into a compact, LLM-readable string."""
    lines: list[str] = []

    if source_language == "zh":
        lines.append("## 用户档案")
        lines.append(report.get("resident_profile", "（无）"))
        lines.append(f"\n## 活动时间线（共 {report['activity_count']} 条活动）")
    else:
        lines.append("## Resident Profile")
        lines.append(report.get("resident_profile", "(none)"))
        lines.append(f"\n## Activity Timeline ({report['activity_count']} activities)")

    for entry in report["timeline"]:
        lines.append(f"  {entry}")

    lines.append("\n## 各时间段活动分布" if source_language == "zh" else "\n## Time-Slot Activity Distribution")
    for slot, stats in report.get("time_slot_patterns", {}).items():
        lines.append(f"  [{slot}]")
        if source_language == "zh":
            lines.append(f"    活动类型占比: {stats['activity_types']}")
            lines.append(f"    所在房间占比: {stats['rooms']}")
        else:
            lines.append(f"    Activity types: {stats['activity_types']}")
            lines.append(f"    Rooms: {stats['rooms']}")

    lines.append("\n## 常见活动转移（bigram）" if source_language == "zh" else "\n## Common Activity Transitions (bigram)")
    for trans, cnt in list(report.get("transition_matrix", {}).items())[:12]:
        lines.append(f"  {trans}（{cnt}次）" if source_language == "zh" else f"  {trans} ({cnt} times)")

    lines.append("\n## 常见三连活动序列（trigram）" if source_language == "zh" else "\n## Common 3-step Sequences (trigram)")
    for trigram, cnt in list(report.get("common_trigrams", {}).items())[:10]:
        lines.append(f"  {trigram}（{cnt}次）" if source_language == "zh" else f"  {trigram} ({cnt} times)")

    lines.append("\n## 各房间使用统计" if source_language == "zh" else "\n## Room Usage Statistics")
    for room, stats in report.get("room_usage", {}).items():
        if source_language == "zh":
            lines.append(
                f"  {room}: 累计 {stats['total_duration_min']} 分钟，"
                f"共 {stats['visit_count']} 次，活动类型: {stats['activity_types']}"
            )
        else:
            lines.append(
                f"  {room}: total {stats['total_duration_min']} min, "
                f"{stats['visit_count']} visits, activity types: {stats['activity_types']}"
            )

    lines.append("\n## 各活动类型平均时长（分钟）" if source_language == "zh" else "\n## Average Duration by Activity Type (minutes)")
    for act_type, avg_min in report.get("avg_duration_by_type", {}).items():
        lines.append(f"  {act_type}: {avg_min} 分钟" if source_language == "zh" else f"  {act_type}: {avg_min} minutes")

    return "\n".join(lines)


# ── Main generation function ──────────────────────────────────────────────────

def generate_habit_profile(
    pattern_report: Dict,
    save_path: Optional[str] = None,
    force_regenerate: bool = False,
) -> Dict:
    """
    Call the LLM to produce a structured habit profile from the pattern report.

    Args:
        pattern_report:   Output of `build_pattern_report()`.
        save_path:        If provided, cache the result to this JSON file.
        force_regenerate: If True, skip cache even if save_path exists.

    Returns:
        Habit profile dict.
    """
    source_language = _infer_source_language(pattern_report)

    # Return cached version if available and compatible
    if save_path and not force_regenerate and Path(save_path).exists():
        with open(save_path, encoding="utf-8") as f:
            cached = json.load(f)
        if (
            cached.get("_prompt_version") == _PROMPT_VERSION
            and cached.get("_source_language") == source_language
        ):
            print(f"  [habit_summarizer] Loaded cached profile from {save_path}")
            return cached
        print(f"  [habit_summarizer] Cached profile at {save_path} is stale for the current source language/prompt version. Regenerating…")

    client = OpenAI(
        api_key=config.LLM_API_KEY,
        base_url=config.LLM_API_BASE,
    )

    user_message = _format_pattern_for_prompt(pattern_report, source_language)

    print(f"  [habit_summarizer] Calling {config.LLM_MODEL} to generate habit profile…")
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[
            {"role": "system", "content": _build_system_prompt(source_language)},
            {"role": "user",   "content": user_message},
        ],
        temperature=0.3,
        response_format={"type": "json_object"},
    )

    raw_json: str = response.choices[0].message.content
    try:
        profile: Dict = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned invalid JSON: {exc}\n---\n{raw_json}") from exc

    profile["simulation_id"] = pattern_report["simulation_id"]
    profile["_source_language"] = source_language
    profile["_prompt_version"] = _PROMPT_VERSION

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(profile, f, ensure_ascii=False, indent=2)
        print(f"  [habit_summarizer] Profile saved → {save_path}")

    return profile


# ── Human-readable formatter (used by predictor) ─────────────────────────────

def format_habit_profile_text(profile: Dict) -> str:
    """Format a habit profile dict as a concise text block for prompt injection."""
    source_language = profile.get("_source_language") or detect_language_from_texts(
        [
            profile.get("overall_description", ""),
            *profile.get("morning_habits", []),
            *profile.get("noon_habits", []),
            *profile.get("afternoon_habits", []),
            *profile.get("evening_habits", []),
            *profile.get("night_habits", []),
        ]
    )
    if source_language == "zh":
        lines: list[str] = ["## 用户习惯画像"]
        lines.append(f"总体描述：{profile.get('overall_description', '')}")
        slot_labels = {
            "morning_habits":   "早晨习惯（5-11点）",
            "noon_habits":      "午间习惯（11-14点）",
            "afternoon_habits": "下午习惯（14-18点）",
            "evening_habits":   "晚间习惯（18-22点）",
            "night_habits":     "夜间习惯（22点后）",
        }
        sequences_heading = "常见行为序列："
        room_heading = "房间偏好："
    else:
        lines = ["## Habit Profile"]
        lines.append(f"Overall description: {profile.get('overall_description', '')}")
        slot_labels = {
            "morning_habits":   "Morning habits (5-11)",
            "noon_habits":      "Noon habits (11-14)",
            "afternoon_habits": "Afternoon habits (14-18)",
            "evening_habits":   "Evening habits (18-22)",
            "night_habits":     "Night habits (after 22:00)",
        }
        sequences_heading = "Common sequences:"
        room_heading = "Room preferences:"

    for key, label in slot_labels.items():
        habits = profile.get(key, [])
        if habits:
            lines.append(f"\n{label}：")
            for h in habits:
                lines.append(f"  - {h}")

    seqs = profile.get("common_sequences", [])
    if seqs:
        lines.append(f"\n{sequences_heading}")
        for s in seqs:
            lines.append(f"  - {s}")

    room_prefs = profile.get("room_preferences", {})
    if room_prefs:
        lines.append(f"\n{room_heading}")
        for room, desc in room_prefs.items():
            lines.append(f"  {room}：{desc}")

    return "\n".join(lines)

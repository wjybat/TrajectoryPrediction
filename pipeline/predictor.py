"""
Phase 3b – LLM Prediction
Assembles the full prompt from:
  • current state / recent history
  • habit profile text (Phase 2 output)
  • retrieved few-shot examples (Phase 3a output)
and calls the LLM to predict the next N activities.

Output schema (JSON):
{
  "prediction_summary": str,
  "predicted_activities": [
    {
      "activity_name":              str,
      "activity_type":              str,
      "room":                       str,
      "estimated_start_time":       "HH:MM",
      "estimated_duration_minutes": int,
      "confidence":                 float (0-1),
      "reasoning":                  str,
      "sub_events": [
        {
          "event_name":                   str,
          "event_type":                   str,
          "estimated_duration_minutes":   int
        }, ...
      ]
    }, ...
  ]
}
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional

from openai import OpenAI

import config
from pipeline.language_utils import detect_language_from_texts, format_vocab_preview

# ── System prompt ─────────────────────────────────────────────────────────────

def _build_system_prompt(source_language: str) -> str:
    if source_language == "zh":
        return """\
你是一位智能家居行为轨迹预测助手。
根据以下三类信息预测用户接下来的行为轨迹：
  1. 当前查询状态与其最近真实历史上下文
  2. 该用户的个人行为习惯画像
  3. 与当前活动相似的历史轨迹样例（few-shots，包含其他历史时刻的上下文与后续）

请遵守以下规则：
1. `prediction_summary` 与 `reasoning` 使用中文。
2. `activity_name`、`activity_type`、`room`、`sub_events[].event_name`、`sub_events[].event_type` 必须尽量复用输入上下文、标签词表、历史样例中已经出现的原始字符串。
3. 不要把英文标签翻译成中文，也不要把中文标签翻译成英文；不要改写已有拼写。
4. `activity_type` 必须复用源数据中的原始活动类型标签，而不是映射成另一套中文类别。

严格按以下 JSON 格式输出，不要输出任何额外内容：
{
  "prediction_summary": "一句话总结预测逻辑",
  "predicted_activities": [
    {
      "activity_name": "活动名称，尽量复用原始标签",
      "activity_type": "活动类型，必须复用原始标签",
      "room": "所在房间，必须复用原始标签",
      "estimated_start_time": "HH:MM",
      "estimated_duration_minutes": 整数,
      "confidence": 0到1之间的小数,
      "reasoning": "简短预测依据",
      "sub_events": [
        {
          "event_name": "子事件名称，尽量复用原始标签",
          "event_type": "事件类型，尽量复用原始标签",
          "estimated_duration_minutes": 整数
        }
      ]
    }
  ]
}\
"""

    return """\
You are a home behavior trajectory prediction assistant.
Predict the user's next trajectory from three sources:
  1. The current query state and its true recent history
  2. The user's habit profile
  3. Retrieved similar historical trajectory examples (few-shot examples with their own context and outcomes)

Follow these rules:
1. Write `prediction_summary` and `reasoning` in English.
2. For `activity_name`, `activity_type`, `room`, `sub_events[].event_name`, and `sub_events[].event_type`, reuse exact labels from the input context, observed vocabulary, or retrieved examples whenever applicable.
3. Never translate labels between English and Chinese. Keep original spelling and casing.
4. `activity_type` must reuse the source dataset's original activity type labels instead of mapping them to a different label set.

Return valid JSON only in this format:
{
  "prediction_summary": "one-sentence summary of the prediction logic",
  "predicted_activities": [
    {
      "activity_name": "activity label, preferably copied from the observed label space",
      "activity_type": "activity type label, reused exactly from source data",
      "room": "room label, reused exactly from source data",
      "estimated_start_time": "HH:MM",
      "estimated_duration_minutes": integer,
      "confidence": float between 0 and 1,
      "reasoning": "short explanation",
      "sub_events": [
        {
          "event_name": "sub-event label, preferably copied from context/examples",
          "event_type": "event type label, preferably copied from context/examples",
          "estimated_duration_minutes": integer
        }
      ]
    }
  ]
}\
"""


# ── Context formatters ────────────────────────────────────────────────────────

def _format_recent_history_summary(recent_history: List[Dict], source_language: str) -> List[str]:
    """Compress recent history into a short query-context summary for the prompt."""
    if not recent_history:
        return []

    window = max(1, min(config.CONTEXT_WINDOW, config.RETRIEVAL_HISTORY_WINDOW))
    history_slice = recent_history[-window:]
    chain = " -> ".join(
        f"{item['activity_name']}[{item['room']}]"
        for item in history_slice
    )
    rooms = " -> ".join(item["room"] for item in history_slice)
    last = history_slice[-1]

    if source_language != "zh":
      return [
        f"Recent {len(history_slice)}-step trajectory chain: {chain}",
        f"Room transitions: {rooms}",
        f"Previous activity: {last['activity_name']} ({last['room']}, {last['duration_min']} min)",
      ]

    return [
        f"最近{len(history_slice)}步轨迹链：{chain}",
        f"房间迁移：{rooms}",
        f"上一活动：{last['activity_name']}（{last['room']}，{last['duration_min']} 分钟）",
    ]


def _format_current_context(
    activity_name: str,
    activity_type: str,
    room: str,
    current_time: str,
    time_slot: str,
    recent_history: List[Dict],
    source_language: str,
) -> str:
    if source_language == "zh":
        lines = ["## 当前状态"]
        lines.append(f"当前时间：{current_time}（{time_slot}）")
        lines.append(f"当前活动：{activity_name}（{room}）")
        lines.append(f"活动类型：{activity_type}")
    else:
        lines = ["## Current Query State"]
        lines.append(f"Current time: {current_time} ({time_slot})")
        lines.append(f"Current activity: {activity_name} ({room})")
        lines.append(f"Activity type: {activity_type}")

    if recent_history:
        lines.append(
            "\n## 当前查询的最近历史摘要"
            if source_language == "zh"
            else "\n## Recent True History of This Query"
        )
        lines.extend(_format_recent_history_summary(recent_history, source_language))

    return "\n".join(lines)


def _format_label_constraints(observed_labels: Optional[Dict[str, List[str]]], source_language: str) -> str:
    if not observed_labels:
        return ""

    names_text = format_vocab_preview(observed_labels.get("activity_names", []), limit=40)
    types_text = format_vocab_preview(observed_labels.get("activity_types", []), limit=25)
    rooms_text = format_vocab_preview(observed_labels.get("rooms", []), limit=25)

    if source_language == "zh":
        return (
            "## 已观测标签词表\n"
            "请优先复用以下历史中已经出现的原始标签，不要翻译，不要中英互转，不要随意改写拼写。\n"
            f"活动名称词表：{names_text}\n"
            f"活动类型词表：{types_text}\n"
            f"房间词表：{rooms_text}"
        )

    return (
        "## Observed Label Vocabulary\n"
        "Prefer reusing the exact original labels below whenever they fit the prediction. "
        "Do not translate labels between English and Chinese, and keep original spelling/casing.\n"
        f"Observed activity names: {names_text}\n"
        f"Observed activity types: {types_text}\n"
        f"Observed rooms: {rooms_text}"
    )


# ── Main prediction function ──────────────────────────────────────────────────

def predict_next_activities(
    activity_name: str,
    activity_type: str,
    room: str,
    current_time: str,
    time_slot: str,
    habit_profile_text: str,
    retrieved_examples_text: str,
    recent_history: Optional[List[Dict]] = None,
    observed_labels: Optional[Dict[str, List[str]]] = None,
    n_steps: int = 3,
) -> Dict:
    """
    Call the LLM and return a structured prediction dict.

    Args:
        activity_name:            Name of the last completed activity.
        activity_type:            Type of the last activity.
        room:                     Room of the last activity.
        current_time:             Predicted start time for the first future activity ("HH:MM").
        time_slot:                Time slot label (morning / noon / …).
        habit_profile_text:       Formatted output of `format_habit_profile_text()`.
        retrieved_examples_text:  Formatted output of `TrajectoryRetriever.format_examples_text()`.
        recent_history:           List of recent activity dicts (most recent last).
        observed_labels:          Unique label vocabulary observed in the resident's history.
        n_steps:                  How many future activities to predict.

    Returns:
        Parsed prediction dict (matches output schema above).
    """
    client = OpenAI(
        api_key=config.LLM_API_KEY,
        base_url=config.LLM_API_BASE,
    )

    source_language = detect_language_from_texts(
      [activity_name, activity_type, room]
      + [item.get("activity_name", "") for item in (recent_history or [])]
      + [item.get("room", "") for item in (recent_history or [])]
      + (observed_labels or {}).get("activity_names", [])
      + (observed_labels or {}).get("activity_types", [])
      + (observed_labels or {}).get("rooms", [])
    )

    context_text = _format_current_context(
        activity_name, activity_type, room,
      current_time, time_slot, recent_history or [], source_language,
    )
    label_constraints = _format_label_constraints(observed_labels, source_language)

    request_line = (
      f"请预测该用户接下来 **{n_steps}** 个活动（含子事件），以 JSON 格式输出。"
      if source_language == "zh"
      else f"Predict the next **{n_steps}** activities for this user (including sub-events) and output JSON only."
    )
    user_message = "\n\n".join(
      part
      for part in [
        context_text,
        label_constraints,
        habit_profile_text,
        retrieved_examples_text,
        request_line,
      ]
      if part
    )

    print(f"  [predictor] Calling {config.LLM_MODEL} for {n_steps}-step prediction…")
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[
        {"role": "system", "content": _build_system_prompt(source_language)},
            {"role": "user",   "content": user_message},
        ],
        temperature=0.4,
        response_format={"type": "json_object"},
    )

    raw_json: str = response.choices[0].message.content
    try:
        result: Dict = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned invalid JSON: {exc}\n---\n{raw_json}") from exc

    return result

from __future__ import annotations

import re
from typing import Iterable, List


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def detect_language_from_texts(texts: Iterable[object]) -> str:
    """Infer whether a collection of labels/descriptions is mainly Chinese or English."""
    cjk_count = 0
    latin_count = 0

    for item in texts:
        if item is None:
            continue
        text = str(item)
        if not text.strip():
            continue
        cjk_count += len(_CJK_RE.findall(text))
        latin_count += len(_LATIN_RE.findall(text))

    if cjk_count == 0 and latin_count == 0:
        return "en"
    if cjk_count >= max(1, latin_count):
        return "zh"
    return "en"


def language_name(language_code: str) -> str:
    return "Chinese" if language_code == "zh" else "English"


def unique_nonempty(values: Iterable[object]) -> List[str]:
    seen = set()
    result: List[str] = []
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def format_vocab_preview(values: Iterable[object], limit: int = 30) -> str:
    items = unique_nonempty(values)
    if not items:
        return "(none)"

    preview = items[:limit]
    suffix = "" if len(items) <= limit else f" ... (+{len(items) - limit} more)"
    return ", ".join(preview) + suffix


def build_observed_label_space(activities: Iterable[object]) -> dict:
    names: List[str] = []
    activity_types: List[str] = []
    rooms: List[str] = []

    for activity in activities:
        names.append(getattr(activity, "name", ""))
        activity_types.append(getattr(activity, "activity_type", ""))
        rooms.append(getattr(activity, "room", ""))

    return {
        "activity_names": unique_nonempty(names),
        "activity_types": unique_nonempty(activity_types),
        "rooms": unique_nonempty(rooms),
    }
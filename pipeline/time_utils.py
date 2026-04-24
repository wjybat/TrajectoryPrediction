from __future__ import annotations

from datetime import datetime

import config


def get_time_slot(dt: datetime) -> str:
    """Map a datetime to a configured time-slot label."""
    hour = dt.hour
    bounds = config.TIME_SLOT_BOUNDS

    for name in ("morning", "noon", "afternoon", "evening"):
        start, end = bounds[name]
        if start <= hour < end:
            return name

    night_start, night_end = bounds["night"]
    if hour >= night_start or hour < (night_end % 24):
        return "night"

    return "night"
"""Albanian public holidays (2023-2026) and calendar helpers.

Moving feasts are listed by hand so the code needs no extra dependency.
Holidays are known in advance, so using them as features is not leakage.
"""
from __future__ import annotations

import datetime as dt

FIXED = {
    (1, 1): "New Year",
    (1, 2): "New Year (2nd day)",
    (3, 14): "Summer Day",
    (3, 22): "Nevruz",
    (5, 1): "Labour Day",
    (10, 19): "Mother Teresa Day",
    (11, 22): "Alphabet Day",
    (11, 28): "Independence Day",
    (11, 29): "Liberation Day",
    (12, 8): "National Youth Day",
    (12, 25): "Christmas",
}

MOVING = {
    "2023-04-09": "Catholic Easter", "2023-04-16": "Orthodox Easter",
    "2023-04-21": "Eid al-Fitr", "2023-06-28": "Eid al-Adha",
    "2024-03-31": "Catholic Easter", "2024-05-05": "Orthodox Easter",
    "2024-04-10": "Eid al-Fitr", "2024-06-17": "Eid al-Adha",
    "2025-04-20": "Easter (both rites)",
    "2025-03-31": "Eid al-Fitr", "2025-06-07": "Eid al-Adha",
    "2026-04-05": "Catholic Easter", "2026-04-12": "Orthodox Easter",
    "2026-03-20": "Eid al-Fitr", "2026-05-27": "Eid al-Adha",
}


def holiday_name(day: dt.date) -> str:
    """Name of the public holiday on `day`, or an empty string."""
    return MOVING.get(day.isoformat()) or FIXED.get((day.month, day.day), "")


def is_holiday(day: dt.date) -> bool:
    return holiday_name(day) != ""

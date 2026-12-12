"""Date windows for chunked Savant pulls.

Windows are cut from the season start in fixed steps, so the same season always produces the
same partition names. That is what makes skip-if-exists caching safe.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True, order=True)
class Window:
    start: date
    end: date  # inclusive

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"window ends before it starts: {self.start} > {self.end}")

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    @property
    def name(self) -> str:
        return f"{self.start.isoformat()}_{self.end.isoformat()}"


def season_windows(start: date, end: date, days: int) -> list[Window]:
    """Cut [start, end] into consecutive windows of `days` days; the last one may be shorter."""
    if days < 1:
        raise ValueError("days must be >= 1")
    out: list[Window] = []
    cur = start
    while cur <= end:
        last = min(cur + timedelta(days=days - 1), end)
        out.append(Window(cur, last))
        cur = last + timedelta(days=1)
    return out


def split(window: Window) -> tuple[Window, Window]:
    """Halve a window that came back at the row cap. A one-day window cannot be split."""
    if window.days < 2:
        raise ValueError(f"cannot split a one-day window ({window.start})")
    mid = window.start + timedelta(days=window.days // 2 - 1)
    return Window(window.start, mid), Window(mid + timedelta(days=1), window.end)

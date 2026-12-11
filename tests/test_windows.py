from datetime import date

import pytest

from wit.ingest.windows import Window, season_windows, split


def test_windows_cover_season_without_gaps_or_overlap() -> None:
    ws = season_windows(date(2025, 3, 28), date(2025, 4, 6), 3)
    assert [w.name for w in ws] == [
        "2025-03-28_2025-03-30",
        "2025-03-31_2025-04-02",
        "2025-04-03_2025-04-05",
        "2025-04-06_2025-04-06",
    ]
    assert sum(w.days for w in ws) == 10


def test_windows_are_deterministic() -> None:
    a = season_windows(date(2024, 3, 29), date(2024, 9, 29), 3)
    b = season_windows(date(2024, 3, 29), date(2024, 9, 29), 3)
    assert a == b


def test_split_halves_and_preserves_days() -> None:
    first, second = split(Window(date(2025, 6, 1), date(2025, 6, 5)))
    assert (first.days, second.days) == (2, 3)
    assert first.end.toordinal() + 1 == second.start.toordinal()


def test_cannot_split_one_day() -> None:
    with pytest.raises(ValueError):
        split(Window(date(2025, 6, 1), date(2025, 6, 1)))


def test_window_rejects_reversed_dates() -> None:
    with pytest.raises(ValueError):
        Window(date(2025, 6, 2), date(2025, 6, 1))

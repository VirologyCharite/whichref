from __future__ import annotations

import os

import pytest

from whichref.threads import resolve_thread_count


@pytest.mark.parametrize(
    ("threads", "cpu_count", "expected"),
    [
        (4, 8, 4),
        (1, 8, 1),
        (0, 8, 8),
        (-2, 8, 6),
        (-10, 8, 1),
        (0, None, 1),
    ],
)
def test_resolve_thread_count(
    monkeypatch: pytest.MonkeyPatch, threads: int, cpu_count: int | None, expected: int
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: cpu_count)
    assert resolve_thread_count(threads) == expected

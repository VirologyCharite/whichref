from __future__ import annotations

import os


def resolve_thread_count(threads: int) -> int:
    """Resolve a --threads value: >0 exact, 0 all cores, <0 all-but-N."""
    if threads > 0:
        return threads
    available = os.cpu_count() or 1
    if threads == 0:
        return available
    return max(1, available + threads)

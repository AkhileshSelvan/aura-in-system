"""Shared errors, IST clock and backoff for the data pipeline."""

from __future__ import annotations

import random
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from src.risk.session_calendar import IST

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

Sleep = Callable[[float], None]
Clock = Callable[[], datetime]
Uniform = Callable[[float, float], float]


class DataPipelineError(Exception):
    """Base error. Messages are safe to print: they never embed secrets or raw responses."""


def ist_now() -> datetime:
    return datetime.now(IST)


def backoff_delay(
    attempt: int, base: float, cap: float, uniform: Uniform = random.uniform
) -> float:
    """Exponential delay for 0-based ``attempt`` plus up to 50% jitter, never above ``cap``."""
    delay = min(cap, base * 2.0**attempt)
    return min(cap, delay + uniform(0.0, delay / 2))

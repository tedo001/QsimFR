"""Shot budget management.

A :class:`ShotBudget` caps the total number of shots spent by a workflow and
splits the shots of one expectation value across its measurement groups.
Allocation follows the variance-optimal rule for a fixed total: group ``g``
receives shots proportional to the 1-norm of its coefficients.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Sequence

__all__ = ["ShotBudget", "BudgetExceededError"]


class BudgetExceededError(RuntimeError):
    pass


@dataclass
class ShotBudget:
    total: int | None = None  # None: unlimited
    per_circuit_max: int | None = None
    min_shots: int = 1
    used: int = 0
    history: list[tuple[str, int]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def remaining(self) -> float:
        return math.inf if self.total is None else self.total - self.used

    def can_afford(self, shots: int) -> bool:
        return self.total is None or self.used + shots <= self.total

    def consume(self, shots: int, label: str = "") -> int:
        if self.per_circuit_max is not None and shots > self.per_circuit_max:
            raise BudgetExceededError(f"{shots} shots exceed the per-circuit limit {self.per_circuit_max}")
        with self._lock:
            if not self.can_afford(shots):
                raise BudgetExceededError(f"shot budget exhausted: need {shots}, have {self.remaining}")
            self.used += shots
            self.history.append((label, shots))
        return shots

    def allocate(self, weights: Sequence[float], shots: int) -> list[int]:
        """Split ``shots`` over groups in proportion to ``weights`` (at least ``min_shots`` each)."""
        k = len(weights)
        if k == 0:
            return []
        if shots < self.min_shots * k:
            raise BudgetExceededError(f"{shots} shots cannot cover {k} groups")
        w = [abs(x) for x in weights]
        tot = sum(w) or float(k)
        w = [x if sum(w) else 1.0 for x in w]
        spare = shots - self.min_shots * k
        raw = [spare * x / tot for x in w]
        alloc = [self.min_shots + int(r) for r in raw]
        # hand out the remainder by largest fractional part
        rest = shots - sum(alloc)
        order = sorted(range(k), key=lambda i: raw[i] - int(raw[i]), reverse=True)
        for i in order[:rest]:
            alloc[i] += 1
        if self.per_circuit_max is not None:
            alloc = [min(a, self.per_circuit_max) for a in alloc]
        return alloc

    def reset(self) -> None:
        with self._lock:
            self.used = 0
            self.history.clear()

"""Cucumber-style admission control (Wiesner et al., Euro-Par 2022, arXiv 2205.02895).

A delay-tolerant job is admitted only if the forecast free renewable energy
can finish it before its deadline. The strategy shifts both forecasts by
k standard deviations: runtime = mean + k*std, supply = mean - k*std.
Pessimistic (k=+1) admits fewer jobs but violates fewer deadlines.
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np


class Strategy(Enum):
    OPTIMISTIC = -1.0
    EXPECTED = 0.0
    PESSIMISTIC = 1.0


@dataclass(frozen=True)
class Job:
    id: str
    arrival: int  # first slot the job may run in
    deadline: int  # exclusive: the job must finish before this slot
    power_w: float  # power draw while running
    runtime_mean_s: float
    runtime_std_s: float = 0.0


class AdmissionScheduler:
    """Admits jobs one by one, reserving free energy and compute time per slot.

    Compute capacity is one job at a time: each slot offers `slot_hours` of
    compute, shared between all admitted jobs. Jobs may be split over slots.
    """

    def __init__(
        self,
        supply_mean_wh: np.ndarray,
        supply_std_wh: np.ndarray | None = None,
        slot_hours: float = 1.0,
        strategy: Strategy = Strategy.EXPECTED,
    ):
        mean = np.asarray(supply_mean_wh, dtype=float)
        std = np.zeros_like(mean) if supply_std_wh is None else np.asarray(supply_std_wh, dtype=float)

        self.k = strategy.value
        self.free_wh = np.clip(mean - self.k * std, 0, None)
        self.free_hours = np.full(len(mean), float(slot_hours))
        self.plans: dict[str, dict[int, float]] = {}  # job id -> {slot: hours}
        self.jobs: dict[str, Job] = {}

    def admit(self, job: Job) -> bool:
        remaining = max(0.0, job.runtime_mean_s + self.k * job.runtime_std_s) / 3600
        plan: dict[int, float] = {}

        for slot in range(job.arrival, min(job.deadline, len(self.free_wh))):
            if remaining <= 1e-9:
                break
            hours = min(self.free_hours[slot], remaining, self.free_wh[slot] / job.power_w)
            if hours > 0:
                plan[slot] = hours
                remaining -= hours

        if remaining > 1e-9:
            return False

        for slot, hours in plan.items():
            self.free_hours[slot] -= hours
            self.free_wh[slot] -= hours * job.power_w
        self.plans[job.id] = plan
        self.jobs[job.id] = job
        return True

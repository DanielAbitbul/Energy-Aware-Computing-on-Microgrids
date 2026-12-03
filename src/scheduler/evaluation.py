"""Replay admitted jobs against actual runtimes and actual renewable supply."""

import numpy as np

from scheduler.admission import AdmissionScheduler


def evaluate(
    scheduler: AdmissionScheduler,
    actual_runtime_s: dict[str, float],
    actual_supply_wh: np.ndarray,
    n_submitted: int,
    violation_penalty: float = 1.0,
) -> dict[str, float]:
    """Score a finished admission run.

    A job violates its QoS if its actual runtime exceeds the hours reserved
    for it. Planned energy beyond the actual supply in a slot is drawn from
    the grid.
    """
    violations = 0
    planned_wh = np.zeros(len(actual_supply_wh))

    for job_id, plan in scheduler.plans.items():
        job = scheduler.jobs[job_id]
        if actual_runtime_s[job_id] / 3600 > sum(plan.values()) + 1e-9:
            violations += 1
        for slot, hours in plan.items():
            planned_wh[slot] += hours * job.power_w

    grid_wh = np.clip(planned_wh - actual_supply_wh, 0, None).sum()
    accepted = len(scheduler.plans)

    return {
        "acceptance_rate": accepted / n_submitted if n_submitted else 0.0,
        "violations": violations,
        "grid_wh": float(grid_wh),
        "renewable_wh": float(planned_wh.sum() - grid_wh),
        "penalty": violations * violation_penalty,
    }

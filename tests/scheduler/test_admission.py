import numpy as np

from scheduler.admission import AdmissionScheduler, Job, Strategy
from scheduler.evaluation import evaluate


def make_job(job_id="a", runtime=3600.0, std=0.0, deadline=4):
    return Job(job_id, arrival=0, deadline=deadline, power_w=100.0,
               runtime_mean_s=runtime, runtime_std_s=std)


def test_admits_when_energy_suffices():
    s = AdmissionScheduler(np.full(4, 100.0))
    assert s.admit(make_job())
    assert s.plans["a"] == {0: 1.0}


def test_rejects_when_deadline_too_tight():
    s = AdmissionScheduler(np.full(4, 100.0))
    assert not s.admit(make_job(runtime=2 * 3600, deadline=1))
    assert s.plans == {}


def test_reservations_are_consumed():
    s = AdmissionScheduler(np.array([100.0, 0.0]))
    assert s.admit(make_job("a", deadline=2))
    assert not s.admit(make_job("b", deadline=2))


def test_pessimistic_is_stricter_than_optimistic():
    supply, std = np.full(4, 100.0), np.full(4, 20.0)
    job = make_job(runtime=3600, std=600, deadline=1)
    optimistic = AdmissionScheduler(supply, std, strategy=Strategy.OPTIMISTIC)
    pessimistic = AdmissionScheduler(supply, std, strategy=Strategy.PESSIMISTIC)
    assert optimistic.admit(job)
    assert not pessimistic.admit(job)


def test_evaluate_counts_violation_and_grid_use():
    s = AdmissionScheduler(np.full(2, 100.0))
    s.admit(make_job(deadline=2))
    result = evaluate(s, {"a": 2 * 3600.0}, np.array([50.0, 50.0]), n_submitted=1)
    assert result["violations"] == 1
    assert result["grid_wh"] == 50.0
    assert result["renewable_wh"] == 50.0

"""Local tests for the Fault curriculum:  python tests/test_curriculum.py

Plain asserts (no pytest dependency); also collected by pytest if it is installed."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from me5418_fault.fault_model import (  # noqa: E402
    CurriculumConfig, FaultCurriculum, FaultDistribution, FaultSchedule,
)

DIST = FaultDistribution()


def sampled(stage, n=40000, seed=0):
    cur = FaultCurriculum(CurriculumConfig(), n)
    cur.stage = stage
    sch = FaultSchedule(n)
    cur.sample(sch, torch.arange(n), DIST, generator=torch.Generator().manual_seed(seed))
    return cur, sch


def test_stage_sampling_replay_and_fixed_parts():
    for stage, (lo, hi) in ((1, (0.6, 1.0)), (2, (0.3, 1.0))):
        cur, sch = sampled(stage)
        has = sch.has_fault
        assert abs(has.float().mean().item() - 0.85) < 0.01                    # fault probability unchanged
        rep = cur.ep_replay
        assert not (rep & ~has).any()                                            # replay only for faulty episodes
        assert abs(rep[has].float().mean().item() - 0.2) < 0.01
        a = sch.alpha[has & ~rep]
        assert a.min() >= lo and a.max() <= hi and abs(a.mean().item() - (lo + hi) / 2) < 0.01
        ar = sch.alpha[rep]                                                      # replay: the final mix
        assert abs((ar < 0.2).float().mean().item() - 0.5) < 0.03
        onset = sch.onset[has]
        assert onset.min() >= 0 and onset.max() <= 10
        assert torch.all(cur.ep_stage == stage)
    cur, sch = sampled(3)
    assert not cur.ep_replay.any()
    assert abs((sch.alpha[sch.has_fault] < 0.2).float().mean().item() - 0.5) < 0.01


def feed(cur, n, alpha=0.7, survived=True, track=0.7, healthy=1.0, replay=False, started=True, iteration=0,
         stage=None, has_fault=True):
    """Pretend n episodes (env ids 0..n-1) ended with these properties."""
    ids = torch.arange(n)
    cur.ep_replay[ids] = replay
    cur.ep_stage[ids] = cur.stage if stage is None else stage
    full = lambda v, dt=torch.float: torch.full((n,), v, dtype=dt)
    cur.record(ids, full(alpha), full(has_fault, torch.bool), full(started, torch.bool), full(survived, torch.bool),
               full(track), full(healthy), iteration)


def fresh():
    return FaultCurriculum(CurriculumConfig(), 4000)


def test_gate_needs_2000_eligible_and_excludes_replay_band_and_unstarted():
    cur = fresh()
    feed(cur, 500, has_fault=False)                   # healthy reference 1.0
    feed(cur, 1999)
    assert cur.gate()["eligible"] == 1999 and not cur.gate()["passed"]
    for kw in ({"replay": True}, {"alpha": 0.85}, {"alpha": 0.55}, {"started": False}, {"stage": 2}):
        feed(cur, 100, **kw)
        assert cur.gate()["eligible"] == 1999, kw
    feed(cur, 1)
    g = cur.gate()
    assert g["eligible"] == 2000 and g["passed"] and abs(g["tracking_ratio"] - 0.7) < 1e-6
    feed(cur, 3000)                                   # window keeps only the most recent 2000
    assert cur.gate()["eligible"] == 2000


def test_gate_thresholds():
    for kw, ok in (({"track": 0.59}, False), ({"track": 0.61}, True)):
        cur = fresh()
        feed(cur, 500, has_fault=False)
        feed(cur, 2000, **kw)
        assert cur.gate()["passed"] == ok, kw
    cur = fresh()
    feed(cur, 500, has_fault=False)
    feed(cur, 1660)
    feed(cur, 340, survived=False)                    # 83 % survival
    assert not cur.gate()["passed"]


def test_two_consecutive_checks_and_minimum_stage_length():
    cur = fresh()
    feed(cur, 500, has_fault=False)
    feed(cur, 2000)
    assert cur.step(50)["passed"] and cur.stage == 1                  # one pass is not enough
    log = cur.step(100)
    assert log["passed"] and log["stage"] == 2 and not log["forced"]
    # stage 2: statistics were cleared; old-band episodes do not count
    assert cur.gate()["eligible"] == 0
    feed(cur, 500, has_fault=False, iteration=110)
    feed(cur, 2000, alpha=0.4, iteration=110)
    cur.step(150)
    assert cur.stage == 2
    feed(cur, 2000, alpha=0.4, track=0.1, iteration=190)              # a failing check resets the count
    cur.step(200)
    feed(cur, 2000, alpha=0.4, iteration=240)
    assert cur.gate()["tracking_ratio"] != cur.gate()["tracking_ratio"]    # nan: no healthy episodes since 240
    feed(cur, 500, has_fault=False, iteration=240)                     # healthy reference of the same period
    cur.step(250)
    assert cur.stage == 2
    cur.step(300)
    assert cur.stage == 3


def test_minimum_iterations_per_stage():
    cur = FaultCurriculum(CurriculumConfig(), 4000)
    cur.stage, cur.stage_start, cur.last_check = 2, 120, 100
    feed(cur, 500, has_fault=False)
    feed(cur, 2000, alpha=0.4)
    cur.step(150)
    cur.step(200)                      # two passes, but only 80 iterations in stage 2
    assert cur.stage == 2
    cur.step(250)
    assert cur.stage == 3


def test_forced_moves_and_no_moving_down():
    cur = fresh()
    for it in range(1, 1201):
        log = cur.step(it)
        if it == 500:
            assert log["forced"] and log["stage"] == 2 and log["stage_before"] == 1
        if it == 1000:
            assert log["forced"] and log["stage"] == 3
    assert cur.stage == 3
    assert [h["iteration"] for h in cur.history if h["forced"]] == [500, 1000]
    # never below the final stage, checks keep being logged
    assert all(h["stage"] >= h["stage_before"] for h in cur.history)
    assert cur.history[-1]["iteration"] == 1200


def test_running_episodes_keep_their_stage():
    cur = fresh()
    sch = FaultSchedule(10)
    cur.sample(sch, torch.arange(10), DIST)
    cur._move(100)
    assert torch.all(cur.ep_stage[:10] == 1)          # until resampled
    cur.sample(sch, torch.arange(5), DIST)
    assert torch.all(cur.ep_stage[:5] == 2) and torch.all(cur.ep_stage[5:10] == 1)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} tests passed")

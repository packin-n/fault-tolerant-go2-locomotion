"""Local tests for the evaluation protocol and gait metrics:  python tests/test_metrics.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from me5418_fault.metrics import CMD_RANGE, ONSET_RANGE_S, episode_specs, gait_metrics  # noqa: E402

DT = 0.02


def synthetic(T=500, N=3):
    """Env 0: clean 2 Hz trot, 8 cm lift, no slip. Env 1: like 0 but foot 0 never lifts and slides
    at 0.5 m/s (the pilot's dragged foot). Env 2: 10 Hz chattering, 1 cm lift, sliding."""
    t = np.arange(T) * DT
    contact = np.zeros((T, N, 4), bool); z = np.zeros((T, N, 4)); v = np.zeros((T, N, 4))
    for k, phase in enumerate((0.0, 0.5, 0.5, 0.0)):
        c = ((2.0 * t + phase) % 1.0) < 0.6                          # 2 Hz, duty factor 0.6
        contact[:, 0, k] = c; z[:, 0, k] = np.where(c, 0.02, 0.10)
        contact[:, 1, k] = c; z[:, 1, k] = np.where(c, 0.02, 0.10)
        c10 = ((10.0 * t + phase) % 1.0) < 0.6
        contact[:, 2, k] = c10; z[:, 2, k] = np.where(c10, 0.02, 0.03); v[:, 2, k] = 0.6
    contact[:, 1, 0] = True; z[:, 1, 0] = 0.02; v[:, 1, 0] = 0.5
    sat = np.zeros((T, N), bool); sat[:50, 2] = True
    return contact, z, v, sat


def test_gait_metrics_separate_good_and_bad_gaits():
    contact, z, v, sat = synthetic()
    mask = np.ones(contact.shape[:2], bool)
    g = gait_metrics(contact, z, v, sat, mask, DT, np.ones((3, 4), bool))
    assert abs(g["td_hz_min"][0] - 2.0) < 0.05 and abs(g["td_hz_max"][0] - 2.0) < 0.05
    assert abs(g["lift_cm_min"][0] - 8.0) < 1e-6 and g["slip_mean"][0] == 0.0
    assert g["td_hz_min"][1] == 0.0 and abs(g["lift_cm_min"][1]) < 1e-6        # dragged foot caught
    assert g["slip_mean"][1] > 0.1
    assert g["td_hz_max"][2] > 9.0 and g["lift_cm_min"][2] < 1.5 and g["slip_mean"][2] > 0.5
    assert abs(g["sat_frac"][2] - 0.1) < 1e-6
    assert abs(g["window_s"][0] - 500 * DT) < 1e-9


def test_gait_metrics_respect_window_and_excluded_feet():
    contact, z, v, sat = synthetic()
    feet = np.ones((3, 4), bool); feet[1, 0] = False                          # exclude the dead foot
    g = gait_metrics(contact, z, v, sat, np.ones(contact.shape[:2], bool), DT, feet)
    assert abs(g["td_hz_min"][1] - 2.0) < 0.05 and g["slip_mean"][1] == 0.0
    mask = np.zeros(contact.shape[:2], bool); mask[:100] = True               # first 2 s only
    g = gait_metrics(contact, z, v, sat, mask, DT, np.ones((3, 4), bool))
    assert abs(g["window_s"][0] - 2.0) < 1e-9 and abs(g["td_hz_min"][0] - 2.0) < 0.05


def test_episode_specs_paired_and_in_range():
    specs = episode_specs(per_joint=2, healthy=3, alphas=[0.0, 0.3], seed=1)
    assert len(specs) == 3 + 12 * 2 * 2
    assert specs == episode_specs(per_joint=2, healthy=3, alphas=[0.0, 0.3], seed=1)   # deterministic
    by_ep = {}
    for s in specs:
        by_ep.setdefault(s["episode"], []).append(s)
    for group in by_ep.values():                 # same command/onset/joint across alphas
        assert len({(tuple(s["command"]), s["onset"], s["joint"]) for s in group}) == 1
    for s in specs:
        assert ONSET_RANGE_S[0] <= s["onset"] <= ONSET_RANGE_S[1]
        if any(s["command"]):
            assert all(lo <= c <= hi for c, (lo, hi) in zip(s["command"], CMD_RANGE))
    assert sorted({s["joint"] for s in specs}) == [-1] + list(range(12))


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} tests passed")

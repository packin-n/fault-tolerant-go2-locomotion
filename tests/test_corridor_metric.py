"""Local tests for the Corridor progress score:
    python tests/test_corridor_metric.py

Plain asserts (no pytest dependency); also collected by pytest if it is installed."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from me5418_fault.metrics import (  # noqa: E402
    TEST_LOADS, corridor_episode_specs, corridor_progress, mission_success, sign_reversals,
)

DT, V, T_S = 0.02, 0.25, 15.0
T = int(round(T_S / DT))
ONSET = 3.0
K0 = int(round(ONSET / DT))
t = (np.arange(T) + 1) * DT                        # time of step k's data
POST = V * (T_S - ONSET)                           # scheduled distance after the fault


def run(s, e=None, h=None, tilt=None, alive=None, onset=ONSET):
    s = np.asarray(s, float)[:, None]
    z = lambda x, d: np.full_like(s, d) if x is None else np.asarray(x, float)[:, None]
    alive = np.ones_like(s, bool) if alive is None else np.asarray(alive, bool)[:, None]
    return {k: v[0] for k, v in corridor_progress(s, z(e, 0.0), z(h, 0.28), z(tilt, 0.0), alive,
                                                  np.array([int(round(onset / DT))]), DT, V).items()}


def test_standing_still():
    assert run(np.zeros(T))["q"] == 0.0


def test_walking_straight_at_v():
    r = run(V * t)
    assert abs(r["q"] - 1.0) < 1e-9 and not r["fell"] and not r["exited"]
    assert mission_success(np.array([r["q"]]), np.array([r["fell"]]), np.array([r["exited"]]))[0]


def test_trotting_speed_swing_within_strides():
    # 2 Hz stride, speed swinging +-40 % around v: s = v t - 0.4 v cos(4 pi t) / (4 pi)
    s = V * t - 0.4 * V * np.cos(4 * np.pi * t) / (4 * np.pi)
    r = run(s)
    assert 0.98 <= r["q"] <= 1.0, r["q"]


def test_back_and_forth_counts_ground_once():
    # walk forward at v until 7 s, back 0.5 m by 9 s, forward again at v
    s = np.where(t < 7, V * t, np.where(t < 9, V * 7 - 0.25 * (t - 7), V * 7 - 0.5 + V * (t - 9)))
    r = run(s)
    # credited: ground from s(t0) = 0.75 to the final 4.0 m, each metre once
    expected = (s[-1] - V * ONSET) / POST
    assert abs(r["q"] - expected) < 1e-6
    assert r["q"] < 0.85


def test_sprint_then_crawl():
    # 2v from the fault for 2 s, then crawling (trunk at 0.12 m) at v
    s = np.where(t < ONSET, V * t, np.where(t < ONSET + 2, V * ONSET + 2 * V * (t - ONSET),
                                             V * ONSET + 4 * V + V * (t - ONSET - 2)))
    h = np.where(t < ONSET + 2, 0.28, 0.12)
    r = run(s, h=h)
    assert abs(r["q"] - V * 2 / POST) < 0.003         # no more than the schedule allowed during the sprint
    assert abs(r["crawl_s"] - (T_S - ONSET - 2)) < 0.03


def test_leaving_the_corridor_halfway():
    half = ONSET + (T_S - ONSET) / 2
    r = run(V * t, e=np.where(t < half, 0.0, 0.5))
    assert abs(r["q"] - 0.5) < 0.01 and r["exited"] and not r["fell"]


def test_falling_halfway():
    half = ONSET + (T_S - ONSET) / 2
    r = run(V * t, alive=t < half)
    assert abs(r["q"] - 0.5) < 0.01 and r["fell"] and not r["exited"]


def test_one_second_crouch_in_the_middle():
    mid = ONSET + 5.0
    r = run(V * t, h=np.where((t >= mid) & (t < mid + 1), 0.15, 0.28))
    assert abs(r["q"] - (1 - 1.0 / (T_S - ONSET))) < 0.005, r["q"]


def test_tilt_also_makes_posture_unusable():
    mid = ONSET + 5.0
    r = run(V * t, tilt=np.where((t >= mid) & (t < mid + 1), np.radians(25), 0.0))
    assert abs(r["q"] - (1 - 1.0 / (T_S - ONSET))) < 0.005


def test_fall_or_exit_before_the_fault():
    assert run(V * t, alive=t < 2.0)["q"] == 0.0
    assert run(V * t, e=np.where((t > 1.0) & (t < 1.5), 0.45, 0.0))["q"] == 0.0


def test_catching_up_after_a_stumble_is_credited():
    # stops for 1 s mid-way, then walks at 2v for 1 s, back on schedule
    mid = ONSET + 4.0
    s = np.where(t < mid, V * t, np.where(t < mid + 1, V * mid, np.where(t < mid + 2, V * mid + 2 * V * (t - mid - 1),
                                                                          V * t)))
    assert abs(run(s)["q"] - 1.0) < 1e-6


def test_first_second_window():
    s = (V * t)[:, None]
    z = np.zeros_like(s)
    one = lambda alive: corridor_progress(s, z, z + 0.28, z, alive[:, None], np.array([K0]), DT, V,
                                          end_step=np.array([K0 + 50]))["q"][0]
    assert abs(one(np.ones(T, bool)) - 1.0) < 1e-9
    assert abs(one(t < ONSET + 0.5) - 0.5) < 0.03
    assert abs(one(t < ONSET + 5.0) - 1.0) < 1e-9      # a later fall does not count in the first second


def test_yaw_reversals_with_hysteresis():
    tt = np.arange(500) * DT
    wobble = 0.3 * np.sin(2 * np.pi * 1.0 * tt)               # 1 Hz left/right: 2 reversals per second
    noise = 0.05 * np.sin(2 * np.pi * 7.0 * tt)               # below the threshold: no reversals
    x = np.stack((wobble, noise, np.full_like(tt, 0.2)), -1)
    n = sign_reversals(x, np.ones_like(x, bool))
    assert abs(n[0] - 2 * 10) <= 1 and n[1] == 0 and n[2] == 0


def test_specs_are_paired_across_loads_and_alphas():
    specs = corridor_episode_specs(per_cell=2, healthy_per_load=3, alphas=[0.0, 0.3], seed=4)
    assert len(specs) == len(TEST_LOADS) * (3 + 12 * 2 * 2)
    key = lambda sp: (sp["joint"], sp["onset"], sp["alpha"])
    per_load = {}
    for sp in specs:
        per_load.setdefault(sp["load"], []).append(key(sp))
    first = per_load["L0"]
    assert all(v == first for v in per_load.values())         # same faults and onsets for every load
    assert specs == corridor_episode_specs(per_cell=2, healthy_per_load=3, alphas=[0.0, 0.3], seed=4)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} tests passed")

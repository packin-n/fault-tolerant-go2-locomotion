"""Local tests for the redesigned reward terms:  python tests/test_rewards.py

Plain asserts (no pytest dependency); also collected by pytest if it is installed."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from me5418_fault.rewards import (  # noqa: E402
    COST_TERMS, KEPT_BASE_TERMS, NEW_TERM_WEIGHTS, REMOVED_BASE_TERMS, REPLACED_BASE_TERMS,
    FAULT_TRACKING_GAIN, belly_clearance, corridor_offset, dead_calf_contact, failed_thigh_contact, load_acc_l2,
    track_ang_vel_z_strict, track_orientation_level, without_fault_gain,
)

# the 26 terms of base-task FaultLocomotionEnv._get_rewards (v2.3.2)
BASE_TERMS = {
    "track_height_exp", "track_lin_vel_xy_exp", "track_lin_vel_z_l2", "track_orientation_l2", "track_ang_vel_xy_l2",
    "track_ang_vel_z_exp", "undesired_contacts", "action_rate_l2", "action_smoothness_l2", "joints_hip_pos_l2",
    "joints_thigh_pos_l2", "joints_calf_pos_l2", "joints_acc_l2", "joints_torques_l2", "joints_energy_l1",
    "feet_air_time", "feet_air_time_variance", "feet_height_clearance_aperiodic", "feet_height_clearance_periodic",
    "feet_slide", "feet_to_hip_distance_l2", "com_support_polygon", "feet_vertical_surface_contacts",
    "periodic_contact_suggestion", "stance_contact_suggestion", "two_legs_track_height_exp",
}


def test_term_bookkeeping():
    kept, replaced, removed = set(KEPT_BASE_TERMS), set(REPLACED_BASE_TERMS), set(REMOVED_BASE_TERMS)
    assert len(BASE_TERMS) == 26
    assert kept | replaced | removed == BASE_TERMS and len(kept) + len(replaced) + len(removed) == 26
    assert len(kept) + len(NEW_TERM_WEIGHTS) == 24          # 26 - 6 removed + 4 new
    assert not set(NEW_TERM_WEIGHTS) & BASE_TERMS        # new names never collide with base-task logs


def test_weight_signs():
    for name, w in NEW_TERM_WEIGHTS.items():
        assert (w < 0) == (name in COST_TERMS), name


def test_costs_are_non_negative_and_zero_when_ideal():
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)
    n = 1000
    on = torch.ones(n)
    assert torch.all(corridor_offset(r(n), on) >= 0) and torch.all(corridor_offset(torch.zeros(n), on) == 0)
    assert torch.all(track_orientation_level(r(n), r(n), r(n)) >= 0)
    assert torch.all(track_orientation_level(torch.zeros(n), torch.zeros(n), torch.zeros(n)) == 0)
    assert torch.all(load_acc_l2(r(n, 3), r(n, 3), 0.02, on) >= 0)
    v = r(n, 3)
    assert torch.all(load_acc_l2(v, v, 0.02, on) == 0)
    assert torch.all(belly_clearance(r(n).abs()) >= 0)
    c = torch.rand(n, 4, generator=g) < 0.5
    f = torch.rand(n, 4, generator=g) < 0.5
    val = failed_thigh_contact(c, f)
    assert torch.all((val == 0) | (val == 1))


def test_values():
    # strict yaw kernel: perfect = 1, x1.5 with a failed leg, 0.3 rad/s error -> exp(-1.8)
    one = torch.tensor([True, False])
    k = track_ang_vel_z_strict(torch.zeros(2), torch.zeros(2), one)
    assert torch.allclose(k, torch.tensor([1.5, 1.0]))
    assert math.isclose(track_ang_vel_z_strict(torch.zeros(1), torch.tensor([0.3]), torch.tensor([False])).item(),
                        math.exp(-1.8), rel_tol=1e-5)
    # corridor: 0.4 m -> 1, capped at 4 from 0.8 m, off for robots on random commands
    e = torch.tensor([0.4, -0.4, 0.8, 2.0, 0.4])
    assert torch.allclose(corridor_offset(e, torch.tensor([1.0, 1, 1, 1, 0])), torch.tensor([1.0, 1, 4, 4, 0]))
    # belly (after the pilot fix: hinge at 0.25 m, weight -400): the pilot's 0.18 m crouch costs
    # 400 x 0.07^2 = 1.96 per second, a 0.12 m crawl 400 x 0.13^2 = 6.76; nothing from 0.25 m up
    cost = lambda h: -NEW_TERM_WEIGHTS["belly_clearance"] * belly_clearance(torch.tensor([h])).item()
    assert math.isclose(cost(0.18), 1.96, rel_tol=1e-4) and math.isclose(cost(0.12), 6.76, rel_tol=1e-4)
    assert cost(0.25) == 0 and cost(0.29) == 0
    # tilt: level target even after a fault (no pitch offset)
    assert math.isclose(track_orientation_level(torch.tensor([0.1]), torch.tensor([0.05]), torch.zeros(1)).item(),
                        0.0125, rel_tol=1e-5)
    # load acceleration: 0.1 m/s change over 0.02 s = 5 m/s^2 -> 25; reset step masked
    a = load_acc_l2(torch.tensor([[0.1, 0, 0], [0.1, 0, 0]]), torch.zeros(2, 3), 0.02, torch.tensor([1.0, 0.0]))
    assert torch.allclose(a, torch.tensor([25.0, 0.0]))
    # thigh contact counts only on failed legs
    contact = torch.tensor([[True, False, False, False], [True, False, False, False]])
    failed = torch.tensor([[True, False, False, False], [False, True, False, False]])
    assert torch.equal(failed_thigh_contact(contact, failed), torch.tensor([1.0, 0.0]))


def test_r1_r2_changes():
    # the gain comes out only while one leg is failed
    value = torch.tensor([FAULT_TRACKING_GAIN * 0.8, 0.8])
    assert torch.allclose(without_fault_gain(value, torch.tensor([True, False])), torch.tensor([0.8, 0.8]))
    # contact counts only on the leg whose calf is below the threshold, and 0.3 itself is not failed
    contact = torch.tensor([[True, False, False, False]] * 4)
    calf = torch.ones(4, 4)
    calf[0, 0], calf[1, 1], calf[2, 0] = 0.0, 0.0, 0.3
    assert torch.equal(dead_calf_contact(contact, calf, 0.3), torch.tensor([1.0, 0.0, 0.0, 0.0]))


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} tests passed")

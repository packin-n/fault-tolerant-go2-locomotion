"""Local tests for the Isaac-free logic:  python tests/test_fault_model.py

Plain asserts (no pytest dependency); also collected by pytest if it is installed."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from me5418_fault.fault_model import (  # noqa: E402
    FRAME_DIM, FRAME_NOISE_STD, JOINT_NAMES, FaultDistribution, FaultSchedule, ObservationHistory,
    add_frame_noise, failed_status, joint_index, status_to_per_leg,
)


def test_joint_order_matches_base_task_desired_order():
    base_order = ['FL_hip_joint', 'FR_hip_joint', 'RL_hip_joint', 'RR_hip_joint',
                'FL_thigh_joint', 'FR_thigh_joint', 'RL_thigh_joint', 'RR_thigh_joint',
                'FL_calf_joint', 'FR_calf_joint', 'RL_calf_joint', 'RR_calf_joint']
    assert JOINT_NAMES == base_order
    assert joint_index("FL", "thigh") == 4 and joint_index("RR", "calf") == 11
    assert len(FRAME_NOISE_STD) == FRAME_DIM


def test_effectiveness_switches_at_onset_only_for_faulty_joint():
    s = FaultSchedule(3)
    s.set(torch.arange(3), joint=torch.tensor([4, -1, 11]), alpha=torch.tensor([0.0, 0.5, 0.3]),
          onset=torch.tensor([2.0, 1.0, 0.0]))
    before = s.effectiveness(torch.tensor([1.99, 5.0, 0.0]))
    assert torch.all(before[0] == 1) and torch.all(before[1] == 1)       # not yet / healthy
    assert abs(before[2, 11].item() - 0.3) < 1e-6 and before[2, :11].eq(1).all()
    after = s.effectiveness(torch.tensor([2.0, 5.0, 3.0]))
    assert after[0, 4] == 0.0 and after[0].sum() == 11
    assert not s.has_fault[1] and math.isinf(s.onset[1])


def test_sample_respects_distribution():
    g = torch.Generator().manual_seed(0)
    n = 20000
    s = FaultSchedule(n)
    dist = FaultDistribution(fault_prob=0.8, severe_prob=0.5, severe_max=0.2, onset_range_s=(1.0, 3.0))
    s.sample(torch.arange(n), dist, generator=g)
    has = s.has_fault
    assert abs(has.float().mean().item() - 0.8) < 0.02
    a = s.alpha[has]
    assert abs((a < 0.2).float().mean().item() - 0.5) < 0.02 and a.min() >= 0 and a.max() <= 1
    assert torch.all((s.onset[has] >= 1.0) & (s.onset[has] <= 3.0))
    assert torch.all(s.alpha[~has] == 1.0)
    counts = torch.bincount(s.joint[has], minlength=12).float()
    assert counts.min() > 0.8 * counts.mean()                             # all 12 joints used


def test_nominal_distribution_never_faults():
    s = FaultSchedule(1000)
    s.sample(torch.arange(1000), FaultDistribution(fault_prob=0.0))
    assert not s.has_fault.any()
    assert torch.all(s.effectiveness(torch.full((1000,), 100.0)) == 1)


def test_resample_only_touches_given_envs():
    s = FaultSchedule(4)
    s.set(torch.arange(4), torch.tensor([1, 2, 3, 4]), torch.zeros(4), torch.zeros(4))
    s.sample(torch.tensor([2]), FaultDistribution(fault_prob=0.0))
    assert s.joint.tolist()[:2] == [1, 2] and s.joint[3] == 4 and not s.has_fault[2]


def test_status_layout_matches_base_task_permute():
    eff = torch.ones(1, 12)
    eff[0, joint_index("RL", "thigh")] = 0.1
    status = failed_status(eff, threshold=0.3)
    per_leg = status_to_per_leg(status)                   # (N, 4 legs, 3 joints)
    assert per_leg.shape == (1, 4, 3)
    assert per_leg[0, 2, 1] == 0 and per_leg.sum() == 11  # RL leg, thigh joint
    # the base task converts back with permute(0, 2, 1).reshape(N, -1): must be the identity
    assert torch.equal(per_leg.permute(0, 2, 1).reshape(1, -1), status)


def test_history_fills_with_first_frame_and_keeps_order():
    h = ObservationHistory(2, history=3, frame_dim=1)
    out = h.push(torch.tensor([[1.0], [10.0]]))
    assert out.tolist() == [[1, 1, 1], [10, 10, 10]]
    out = h.push(torch.tensor([[2.0], [20.0]]))
    assert out.tolist() == [[1, 1, 2], [10, 10, 20]]         # oldest first
    h.reset(torch.tensor([1]))
    out = h.push(torch.tensor([[3.0], [30.0]]))
    assert out.tolist() == [[1, 2, 3], [30, 30, 30]]         # only env 1 refilled


def test_history_one_is_identity():
    h = ObservationHistory(2, history=1, frame_dim=4)
    f = torch.randn(2, 4)
    assert torch.equal(h.push(f), f)


def test_noise_scales_per_entry():
    std = torch.tensor(FRAME_NOISE_STD)
    frame = torch.zeros(5000, FRAME_DIM)
    noisy = add_frame_noise(frame, std, generator=torch.Generator().manual_seed(1))
    emp = noisy.std(0)
    assert torch.allclose(emp, std, atol=0.05 * std.max())
    assert torch.all(noisy[:, 6:9] == 0) and torch.all(noisy[:, 33:45] == 0)   # command, last action exact


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} tests passed")

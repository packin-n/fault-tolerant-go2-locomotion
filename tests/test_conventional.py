"""CPU tests of the conventional baseline's kinematics:  python tests/test_conventional.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from me5418_fault.conventional import leg_fk, leg_ik, leg_jacobian, to_joints, to_legs, yaw_frame  # noqa: E402

SIDE = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)


def random_q(n=200):
    g = torch.Generator().manual_seed(0)
    q = torch.empty(n, 4, 3, dtype=torch.float64)
    q[..., 0] = torch.empty(n, 4, dtype=torch.float64).uniform_(-0.4, 0.4, generator=g)
    q[..., 1] = torch.empty(n, 4, dtype=torch.float64).uniform_(0.3, 1.4, generator=g)
    q[..., 2] = torch.empty(n, 4, dtype=torch.float64).uniform_(-2.4, -0.9, generator=g)
    return q


def test_default_pose_foot_under_hip():
    q = torch.tensor([[[0.0, 0.9, -1.8]] * 4], dtype=torch.float64)
    p = leg_fk(q, SIDE)[0]
    assert torch.allclose(p[:, 0], torch.zeros(4, dtype=torch.float64), atol=1e-9)
    assert torch.allclose(p[:, 1], 0.0955 * SIDE)
    assert abs(p[0, 2].item() + 2 * 0.213 * torch.cos(torch.tensor(0.9)).item()) < 1e-6


def test_ik_inverts_fk():
    q = random_q()
    q2 = leg_ik(leg_fk(q, SIDE), SIDE)
    assert torch.allclose(q2, q, atol=1e-6), (q2 - q).abs().max()


def test_jacobian_matches_finite_differences():
    q = random_q(50)
    J = leg_jacobian(q, SIDE)
    eps = 1e-6
    for j in range(3):
        dq = torch.zeros_like(q); dq[..., j] = eps
        num = (leg_fk(q + dq, SIDE) - leg_fk(q - dq, SIDE)) / (2 * eps)
        assert torch.allclose(J[..., j], num, atol=1e-6)


def test_joint_order_and_yaw_frame():
    x = torch.arange(12.0).unsqueeze(0)                      # type-major: FL, FR, RL, RR hips, then thighs, calves
    legs = to_legs(x)
    assert legs[0, 1].tolist() == [1.0, 5.0, 9.0] and torch.equal(to_joints(legs), x)
    M = yaw_frame(torch.tensor([[0.0, 0.0, -1.0]]))
    assert torch.allclose(M, torch.eye(3).unsqueeze(0))
    s = torch.sin(torch.tensor(0.2)); c = torch.cos(torch.tensor(0.2))
    M = yaw_frame(torch.tensor([[s, 0.0, -c]]))              # pitched: world up is tilted in the trunk frame
    assert torch.allclose(M[0, :, 2], torch.tensor([-s, 0.0, c]), atol=1e-6)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print("ok ", t.__name__)
    print(f"{len(tests)} tests passed")

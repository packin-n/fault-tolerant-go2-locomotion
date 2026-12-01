"""Local tests for the payload maths (corridor task):  python tests/test_payload.py

Plain asserts (no pytest dependency); also collected by pytest if it is installed."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from me5418_fault.payload import (  # noqa: E402
    PayloadDistribution, box_inertia, combine_trunk_payload, parallel_axis, quat_xyzw_to_matrix,
)

torch.set_default_dtype(torch.float64)
DIST = PayloadDistribution()
# Go2-like trunk: 6.92 kg, CoM a little off the link origin, a full (non-diagonal) inertia
M_T = torch.tensor([6.921])
C_T = torch.tensor([[0.021, 0.0, -0.005]])
I_T = torch.tensor([[0.0270, 0.0001, 0.0002, 0.0001, 0.0970, 0.0, 0.0002, 0.0, 0.1100]])


def combine(payload, inertia=I_T):
    return combine_trunk_payload(M_T, C_T, inertia, torch.tensor([payload]), DIST.height, DIST.box_size)


def test_zero_load_gives_the_trunk_exactly():
    m, c, inertia = combine([0.0, 0.05, -0.03])          # position is irrelevant without a mass
    assert torch.equal(m, M_T) and torch.equal(c, C_T) and torch.equal(inertia, I_T)


def test_mass_and_centre_of_mass():
    m, c, _ = combine([6.0, 0.06, 0.04])
    assert math.isclose(m.item(), 12.921)
    box = C_T[0] + torch.tensor([0.06, 0.04, 0.10])
    expected = (6.921 * C_T[0] + 6.0 * box) / 12.921
    assert torch.allclose(c[0], expected)
    # the combined CoM lies on the segment trunk CoM -> box centre, 6/12.921 of the way
    assert torch.allclose(c[0] - C_T[0], (box - C_T[0]) * 6.0 / 12.921)


def test_inertia_matches_a_brute_force_point_cloud():
    """Trunk as its inertia + point mass, box as a dense grid of point masses, summed about the new CoM."""
    payload = [3.0, -0.06, -0.04]
    m, c, inertia = combine(payload)
    k = 40
    a, b, h = DIST.box_size
    g = lambda s: (torch.arange(k) + 0.5) / k * s - s / 2
    pts = torch.stack(torch.meshgrid(g(a), g(b), g(h), indexing="ij"), -1).reshape(-1, 3)
    centre = C_T[0] + torch.tensor([payload[1], payload[2], DIST.height])
    pts = pts + centre
    I_box = parallel_axis(torch.full((len(pts),), payload[0] / len(pts)), pts - c[0]).sum(0)
    I_trunk = I_T.reshape(3, 3) + parallel_axis(M_T, C_T - c)[0]
    expected = I_trunk + I_box
    # the grid's own discretisation error is m (a^2 + b^2) / (12 k^2) <= 1.3e-5 here
    assert torch.allclose(inertia.reshape(3, 3), expected, atol=2e-5), (inertia.reshape(3, 3), expected)


def test_inertia_symmetric_positive_definite_and_larger():
    _, _, inertia = combine([6.0, 0.08, -0.05])
    I = inertia.reshape(3, 3)
    assert torch.allclose(I, I.T)
    assert torch.all(torch.linalg.eigvalsh(I) > 0)
    # adding mass never lowers any principal moment of the trunk about the axes through the new CoM
    assert torch.all(torch.diagonal(I) > torch.diagonal(I_T.reshape(3, 3)))


def test_quaternion_matrix_is_a_rotation():
    q = torch.nn.functional.normalize(torch.randn(16, 4, generator=torch.Generator().manual_seed(0)), dim=-1)
    R = quat_xyzw_to_matrix(q)
    assert torch.allclose(R @ R.transpose(-1, -2), torch.eye(3).expand(16, 3, 3), atol=1e-12)
    assert torch.allclose(torch.linalg.det(R), torch.ones(16))
    # 90 deg about z maps x to y
    z90 = torch.tensor([0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
    assert torch.allclose(quat_xyzw_to_matrix(z90) @ torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0]))


def test_box_inertia():
    I = box_inertia(torch.tensor([12.0]), (1.0, 2.0, 3.0))[0]
    assert torch.allclose(torch.diagonal(I), torch.tensor([13.0, 10.0, 5.0]))


def test_sampling_ranges_and_empty_fraction():
    p = PayloadDistribution().sample(20000, generator=torch.Generator().manual_seed(3))
    empty = (p == 0).all(-1)
    assert abs(empty.double().mean().item() - 0.2) < 0.015
    loaded = p[~empty]
    assert loaded[:, 0].min() >= 0 and loaded[:, 0].max() <= 6.0 and abs(loaded[:, 0].mean().item() - 3.0) < 0.06
    assert loaded[:, 1].abs().max() <= 0.08 and loaded[:, 2].abs().max() <= 0.05
    assert loaded[:, 1].abs().max() > 0.075 and loaded[:, 2].abs().max() > 0.047      # whole range used


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} tests passed")

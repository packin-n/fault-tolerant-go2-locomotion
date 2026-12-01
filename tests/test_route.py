"""Local tests for the corridor and route controller (corridor task):  python tests/test_route.py

Plain asserts (no pytest dependency); also collected by pytest if it is installed."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from me5418_fault.route import (  # noqa: E402
    RouteController, corridor_coordinates, tilt_from_projected_gravity, wrap_angle, yaw_from_quat_wxyz,
)


def test_corridor_coordinates_in_a_rotated_corridor():
    yaw0 = torch.tensor([math.pi / 2])                    # corridor along world +y
    origin = torch.tensor([[1.0, 2.0]])
    # 0.5 m along the corridor, 0.1 m to its left (world -x), robot heading 10 deg to the left
    s, e, psi = corridor_coordinates(torch.tensor([[0.9, 2.5]]), yaw0 + math.radians(10), origin, yaw0)
    assert math.isclose(s.item(), 0.5, abs_tol=1e-6) and math.isclose(e.item(), 0.1, abs_tol=1e-6)
    assert math.isclose(psi.item(), math.radians(10), abs_tol=1e-6)
    _, _, psi = corridor_coordinates(torch.zeros(1, 2), torch.tensor([3.0]), torch.zeros(1, 2), torch.tensor([-3.0]))
    assert math.isclose(psi.item(), 6.0 - 2 * math.pi, abs_tol=1e-6)        # wrapped


def test_controller_signs_and_limits():
    rc = RouteController()
    v = torch.full((4,), 0.25)
    cmd = rc.command(torch.tensor([0.0, 0.2, 0.0, -5.0]), torch.tensor([0.0, 0.0, 0.1, 0.0]), v)
    assert torch.allclose(cmd[:, 0], v) and torch.all(cmd[:, 1] == 0)
    assert cmd[0, 2] == 0                                   # on the line, aligned: straight
    assert cmd[1, 2] < 0                                    # left of the line: turn right
    assert cmd[2, 2] < 0                                    # heading left: turn right
    assert math.isclose(cmd[3, 2].item(), 0.3, abs_tol=1e-6)   # far right: saturated left turn


def test_closed_loop_returns_to_the_centre_line():
    """Unicycle robot that tracks the command perfectly: from 0.3 m off and 20 deg off it settles on the
    line without leaving the corridor or oscillating much."""
    rc, dt = RouteController(), 0.02
    x, y, yaw = torch.zeros(1), torch.tensor([0.3]), torch.tensor([math.radians(20)])
    es = []
    for _ in range(int(30 / dt)):
        s, e, psi = corridor_coordinates(torch.stack((x, y), -1), yaw, torch.zeros(1, 2), torch.zeros(1))
        cmd = rc.command(e, psi, torch.tensor([0.25]))
        x, y, yaw = x + cmd[:, 0] * torch.cos(yaw) * dt, y + cmd[:, 0] * torch.sin(yaw) * dt, yaw + cmd[:, 2] * dt
        es.append(e.item())
    assert max(abs(v) for v in es) < 0.40
    assert abs(es[-1]) < 0.01
    assert min(es) > -0.05                                  # at most a small overshoot


def test_yaw_and_tilt_helpers():
    a = 0.7
    q = torch.tensor([[math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]])
    assert math.isclose(yaw_from_quat_wxyz(q).item(), a, abs_tol=1e-6)
    g = torch.tensor([[0.0, 0.0, -1.0], [math.sin(0.3), 0.0, -math.cos(0.3)]])
    assert torch.allclose(tilt_from_projected_gravity(g), torch.tensor([0.0, 0.3]), atol=1e-4)
    assert math.isclose(abs(wrap_angle(torch.tensor(3 * math.pi)).item()), math.pi, abs_tol=1e-5)
    assert math.isclose(wrap_angle(torch.tensor(2 * math.pi + 0.5)).item(), 0.5, abs_tol=1e-5)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} tests passed")

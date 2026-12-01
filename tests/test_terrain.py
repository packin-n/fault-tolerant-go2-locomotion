"""Local tests for the rough-ground helpers (run E1):  python tests/test_terrain.py

Plain asserts (no pytest dependency); also collected by pytest if it is installed."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from me5418_fault.metrics import rough_episode_specs  # noqa: E402
from me5418_fault.terrain import (  # noqa: E402
    ROUGH_TEST_GROUPS, first_column, ground_normal, ground_tilt, height_scan, sample_terrain_levels, scan_num_rays,
    terrain_columns,
)

# base-task Go2RoughBlindEnvCfg sub-terrain proportions (v2.3.2), in its dict order
BASE_TERRAIN = {"flat": 0.2, "boxes": 0.1, "star": 0.1, "random_rough": 0.1, "hf_pyramid_slope": 0.1,
            "hf_pyramid_slope_inv": 0.1, "pyramid_stairs": 0.15, "pyramid_stairs_inv": 0.15}


def test_columns_follow_isaac_lab_layout():
    cols = terrain_columns(BASE_TERRAIN, 20)
    assert cols[:4] == ["flat"] * 4 and cols[4:6] == ["boxes"] * 2 and cols[6:8] == ["star"] * 2
    assert cols[8:10] == ["random_rough"] * 2 and cols[10:12] == ["hf_pyramid_slope"] * 2
    assert cols[12:14] == ["hf_pyramid_slope_inv"] * 2
    assert cols[14:17] == ["pyramid_stairs"] * 3 and cols[17:] == ["pyramid_stairs_inv"] * 3
    assert {first_column(cols, s) for s in ROUGH_TEST_GROUPS.values()} == {8, 10, 12, 14, 17}


def test_levels_by_fault():
    g = torch.Generator().manual_seed(0)
    has = torch.rand(20000, generator=g) < 0.85
    lv = sample_terrain_levels(has, 10, g)
    assert lv[has].min() == 0 and lv[has].max() == 4
    assert lv[~has].min() == 0 and lv[~has].max() == 9
    counts = torch.bincount(lv[~has], minlength=10).float()
    assert (counts / counts.mean() - 1).abs().max() < 0.15          # uniform
    assert torch.equal(sample_terrain_levels(torch.tensor([True, False]), 1), torch.tensor([0, 0]))


def grid(a=0.0, b=0.0, noise=0.0):
    xs = torch.linspace(-0.3, 0.3, 4)
    x, y = torch.meshgrid(xs, xs, indexing="ij")
    z = a * x + b * y + 0.7 + noise * torch.randn(x.shape, generator=torch.Generator().manual_seed(1))
    return torch.stack((x.flatten(), y.flatten(), z.flatten()), -1)[None]


def test_ground_tilt():
    up = torch.tensor([[0.0, 0.0, 1.0]])
    # flat ground: same as the tilt against gravity
    assert ground_tilt(up, grid()).item() < 1e-6
    tilted = torch.tensor([[math.sin(0.2), 0.0, math.cos(0.2)]])
    assert math.isclose(ground_tilt(tilted, grid()).item(), 0.2, rel_tol=1e-5)
    # standing square on a 0.4 slope (22 deg): 0 against the ground, 22 deg against gravity
    a = 0.4
    n = torch.tensor([[-a, 0.0, 1.0]]) / math.hypot(a, 1.0)
    assert torch.allclose(ground_normal(grid(a=a)), n, atol=1e-6)
    assert ground_tilt(n, grid(a=a)).item() < 1e-5
    assert math.isclose(ground_tilt(up, grid(a=a)).item(), math.atan(a), rel_tol=1e-5)
    # rolled ground (y slope) and small bumps
    assert math.isclose(ground_tilt(up, grid(b=-0.3)).item(), math.atan(0.3), rel_tol=1e-5)
    assert ground_tilt(up, grid(noise=0.01)).item() < math.radians(5)


def test_teacher_height_scan():
    assert scan_num_rays([1.2, 1.2], 0.1) == 169 and scan_num_rays([0.6, 0.6], 0.2) == 16
    nan, inf = float("nan"), float("inf")
    # sensor at 0.8 m and 0.5 m; hits: flat ground, a 0.1 m step, a hole, no hit (inf: ray left the mesh), nan
    scan = height_scan(torch.tensor([0.8, 0.5]), torch.tensor([[0.0, 0.1, -2.0, inf, nan], [0.0, 0.1, -2.0, -inf, 0.3]]))
    expected = torch.tensor([[0.3, 0.2, 1.0, -1.0, 0.0], [0.0, -0.1, 1.0, 1.0, -0.3]])
    assert torch.allclose(scan, expected, atol=1e-6)
    assert scan.min() >= -1.0 and scan.max() <= 1.0


def test_rough_specs():
    specs = rough_episode_specs(8, 24, 2024, list(ROUGH_TEST_GROUPS), (2, 4))
    assert len(specs) == 5 * 2 * 2 * (24 + 12 * 8) == 2400
    fault = [s for s in specs if s["joint"] >= 0]
    assert len(fault) == 1920 and all(s["alpha"] == 0.0 for s in fault)
    assert len({s["episode"] for s in specs}) == len(specs)
    # paired: the same onsets in every terrain, level and load cell
    key = lambda s: (s["joint"], round(s["onset"], 9))
    cells = {}
    for s in fault:
        cells.setdefault((s["terrain"], s["level"], s["load"]), []).append(key(s))
    assert len(cells) == 20 and len({tuple(v) for v in cells.values()}) == 1


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} tests passed")

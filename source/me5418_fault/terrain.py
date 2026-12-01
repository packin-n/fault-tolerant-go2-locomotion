"""Rough-ground helpers for the exploratory run E1 (condition 5 on rough ground).

Pure PyTorch, no Isaac Lab imports (tests/test_terrain.py).

The base task's rough-blind terrain (Go2RoughBlindEnvCfg) is a grid of 8 x 8 m tiles: rows are difficulty
levels 0-9, columns are sub-terrain types laid out by their proportions (Isaac Lab
TerrainGenerator._generate_curriculum_terrains). A robot spawns at the centre of its tile; on the
pyramid tiles that is the top platform (slopes and stairs go down when walking out) and on the
inverted pyramids the bottom (walking out goes up).
"""
from __future__ import annotations

import math

import torch

# rough test set: name -> base-task sub-terrain
ROUGH_TEST_GROUPS = {
    "bumps": "random_rough",
    "slope_down": "hf_pyramid_slope",
    "slope_up": "hf_pyramid_slope_inv",
    "stairs_down": "pyramid_stairs",
    "stairs_up": "pyramid_stairs_inv",
}
# levels of the test set: middle and top of the range faulty episodes train on (levels 0-4)
ROUGH_TEST_LEVELS = (2, 4)
FAULTY_LEVEL_FRACTION = 0.5         # faulty episodes: lower half of the levels (as the base task's single-leg rule)


def terrain_columns(proportions: dict, num_cols: int) -> list:
    """Sub-terrain name of each tile column, as Isaac Lab lays them out (by proportion, in dict order)."""
    names = list(proportions)
    p = torch.tensor([float(proportions[k]) for k in names], dtype=torch.float64)
    cum = torch.cumsum(p / p.sum(), 0)
    return [names[int(torch.nonzero(i / num_cols + 0.001 < cum)[0])] for i in range(num_cols)]


def first_column(columns: list, sub_terrain: str) -> int:
    return columns.index(sub_terrain)


def sample_terrain_levels(has_fault: torch.Tensor, num_levels: int, generator=None) -> torch.Tensor:
    """Level per episode: healthy episodes uniform over all levels, faulty ones over the lower half."""
    n = has_fault.shape[0]
    top = torch.where(has_fault, max(int(num_levels * FAULTY_LEVEL_FRACTION), 1), num_levels)
    u = torch.rand(n, generator=generator, device=has_fault.device)
    return torch.minimum((u * top).long(), top - 1)


def ground_normal(hits: torch.Tensor) -> torch.Tensor:
    """Unit normal (N, 3) of the least-squares plane z = a x + b y + c through ray hits (N, R, 3)."""
    p = hits - hits.mean(dim=1, keepdim=True)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    sxx, syy, sxy = (x * x).sum(1), (y * y).sum(1), (x * y).sum(1)
    sxz, syz = (x * z).sum(1), (y * z).sum(1)
    det = (sxx * syy - sxy * sxy).clamp(min=1e-9)
    a = (sxz * syy - syz * sxy) / det
    b = (syz * sxx - sxz * sxy) / det
    n = torch.stack((-a, -b, torch.ones_like(a)), dim=-1)
    return n / n.norm(dim=-1, keepdim=True)


def ground_tilt(up_w: torch.Tensor, hits: torch.Tensor) -> torch.Tensor:
    """Angle (rad) between the trunk's up axis (N, 3, world) and the ground normal under the trunk."""
    cos = (ground_normal(hits) * up_w).sum(-1) / up_w.norm(dim=-1).clamp(min=1e-9)
    return torch.acos(cos.clamp(-1.0, 1.0))


# ---- Run T1: inputs of the privileged teacher ----
TEACHER_SCAN_OFFSET = 0.5           # m, subtracted as in the base task's perceptive observation
TEACHER_PAYLOAD_SCALE = (0.1, 10.0, 10.0)     # mass (kg), dx (m), dy (m) to about [-1, 1]
TEACHER_FRAME_DIM = 45                         # the noisy proprioceptive frame (fault_model.FRAME_DIM)
TEACHER_EXTRA_DIM = 12 + 3 + 3 + 169           # effectiveness, load, base velocity, 13 x 13 height scan


def height_scan(sensor_z: torch.Tensor, hits_z: torch.Tensor) -> torch.Tensor:
    """Ground height under each ray relative to the sensor (N, R), the base task's formula for its perceptive
    variant: sensor height - hit height - 0.5 m, rays without a hit as +-1, clipped to [-1, 1]."""
    scan = sensor_z.unsqueeze(1) - hits_z - TEACHER_SCAN_OFFSET
    return torch.nan_to_num(scan, nan=0.0, posinf=1.0, neginf=-1.0).clip(-1.0, 1.0)


def teacher_observation(frame: torch.Tensor, extras: torch.Tensor) -> torch.Tensor:
    """Run T1's 232-D policy input from the student's noisy 45-D frame and the privileged inputs
    (effectiveness 12, scaled load 3, base linear velocity 3, height scan 169), in T1's order."""
    if frame.shape[-1] != TEACHER_FRAME_DIM or extras.shape[-1] != TEACHER_EXTRA_DIM:
        raise ValueError(f"expected {TEACHER_FRAME_DIM} + {TEACHER_EXTRA_DIM} inputs, got "
                         f"{frame.shape[-1]} + {extras.shape[-1]}")
    return torch.cat((frame, extras), dim=-1)


def scan_num_rays(size, resolution: float) -> int:
    """Rays of an Isaac Lab grid pattern of `size` (x, y) in m."""
    return (int(round(size[0] / resolution)) + 1) * (int(round(size[1] / resolution)) + 1)


def slope_angle_deg(slope: float) -> float:
    return math.degrees(math.atan(slope))

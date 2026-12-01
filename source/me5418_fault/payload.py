"""Payload (corridor task): an unknown rigid box fixed on the Go2's back, folded into the trunk body.

The box only adds mass (no collision or visual shape). Its centre sits
`height` above the trunk's default centre of mass, shifted (dx, dy) in the trunk frame (x forward,
y left). The trunk body then gets the combined mass, centre of mass and inertia; the trunk's own
values stay at their defaults (the base task's trunk mass and CoM randomization is replaced, see
env_cfg.CorridorEventCfg).

The maths and the sampling are pure PyTorch (tests/test_payload.py). The two Isaac-facing helpers
(`set_trunk_payload`, `apply_payload`) only use the PhysX tensor views of the articulation and
import nothing from Isaac Lab, so this module also imports without Isaac Sim.

PhysX conventions used here (Isaac Lab 2.3.2 `root_physx_view`, CPU tensors):
    get_masses()   (N, B)       kg
    get_coms()     (N, B, 7)    CoM position in the body's link frame + principal-axes quaternion (x, y, z, w)
    get_inertias() (N, B, 9)    inertia about the CoM, row-major 3x3, in the LINK frame's axes
PhysX derives the quaternion from the inertia (its principal axes) when the inertia is written; read
back in Isaac on 30 Oct 2026 (tests/isaac_payload_check.py): the Go2 trunk's default quaternion
diagonalizes its default inertia to 1e-5.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

# columns of the per-environment payload tensor env._payload
PAYLOAD_DIM = 3          # mass (kg), dx (m), dy (m); all 0 without a load


@dataclass
class PayloadDistribution:
    """Training distribution of the load, drawn once per robot at startup."""
    empty_prob: float = 0.2                       # robots that carry nothing
    mass_range: tuple[float, float] = (0.0, 6.0)  # kg, for the others
    dx_range: tuple[float, float] = (-0.08, 0.08)
    dy_range: tuple[float, float] = (-0.05, 0.05)
    height: float = 0.10                          # box centre above the trunk's default CoM
    box_size: tuple[float, float, float] = (0.25, 0.15, 0.10)   # uniform box, for its own inertia (A5)

    def sample(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """(n, 3) payloads: mass, dx, dy. Empty robots get exactly (0, 0, 0)."""
        u = lambda lo_hi: lo_hi[0] + torch.rand(n, generator=generator) * (lo_hi[1] - lo_hi[0])
        loaded = torch.rand(n, generator=generator) >= self.empty_prob
        p = torch.stack((u(self.mass_range), u(self.dx_range), u(self.dy_range)), dim=-1)
        return p * loaded.unsqueeze(-1)


def quat_xyzw_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """(..., 4) unit quaternions (x, y, z, w) -> (..., 3, 3) rotation matrices (used to check PhysX's principal axes)."""
    x, y, z, w = q.unbind(-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ), dim=-1).reshape(*q.shape[:-1], 3, 3)


def parallel_axis(mass: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Inertia (..., 3, 3) of a point mass (...,) at offset d (..., 3): m ((d.d) I - d d^T)."""
    eye = torch.eye(3, dtype=d.dtype, device=d.device)
    dd = (d * d).sum(-1)[..., None, None]
    return mass[..., None, None] * (dd * eye - d.unsqueeze(-1) * d.unsqueeze(-2))


def box_inertia(mass: torch.Tensor, size: tuple[float, float, float]) -> torch.Tensor:
    """(..., 3, 3) inertia of a uniform box about its centre, axes along the trunk frame."""
    a, b, c = size
    diag = torch.tensor([b * b + c * c, a * a + c * c, a * a + b * b], dtype=mass.dtype, device=mass.device) / 12.0
    return mass[..., None, None] * torch.diag_embed(diag.expand(*mass.shape, 3))


def combine_trunk_payload(trunk_mass, trunk_com, trunk_inertia, payload, height, box_size):
    """Combined trunk + box body.

    trunk_mass (N,), trunk_com (N, 3) link frame, trunk_inertia (N, 9) about the trunk CoM in link-frame
    axes; payload (N, 3) mass, dx, dy. The box's edges are aligned with the trunk link frame.
    Returns mass (N,), com (N, 3) link frame, inertia (N, 9) about the new CoM in link-frame axes.
    A zero mass returns the trunk values exactly.
    """
    m_b, dx, dy = payload.unbind(-1)
    c_b = trunk_com + torch.stack((dx, dy, torch.full_like(dx, height)), dim=-1)
    m = trunk_mass + m_b
    c = (trunk_mass[:, None] * trunk_com + m_b[:, None] * c_b) / m[:, None]
    I = (trunk_inertia.reshape(-1, 3, 3) + parallel_axis(trunk_mass, trunk_com - c)
         + box_inertia(m_b, box_size) + parallel_axis(m_b, c_b - c))
    I = 0.5 * (I + I.transpose(-1, -2))                                      # remove round-off asymmetry
    loaded = (m_b > 0)
    com = torch.where(loaded[:, None], c, trunk_com)
    inertia = torch.where(loaded[:, None], I.reshape(-1, 9), trunk_inertia)
    return torch.where(loaded, m, trunk_mass), com, inertia


# ---- Isaac-facing helpers (PhysX views only) ---------------------------------------------------
def apply_payload(env, env_ids, payload: torch.Tensor, dist: PayloadDistribution, body_name: str = "base"):
    """Write the combined trunk + payload body for env_ids into PhysX (any time, also after startup).

    Reads the trunk defaults (default_mass / default_inertia of the articulation data and the CoM
    cached at the first call, before anything changed it), so applying twice does not accumulate.
    Stores env._payload (N, 3, env device) and refreshes the base task's cached env._body_masses
    (used by com_support_polygon), if it exists already.
    """
    robot = env.scene["robot"]
    view = robot.root_physx_view
    if not hasattr(env, "_payload_default_com"):
        env._payload_default_com = view.get_coms().clone()               # CPU, before any payload
        env._payload = torch.zeros(env.num_envs, PAYLOAD_DIM, device=env.device)
    b = robot.body_names.index(body_name)
    ids = torch.arange(env.num_envs) if env_ids is None else torch.as_tensor(env_ids).cpu().long()
    payload = torch.as_tensor(payload, dtype=torch.float32).cpu()
    d_com = env._payload_default_com[ids, b]
    mass, com, inertia = combine_trunk_payload(
        robot.data.default_mass[ids, b].cpu(), d_com[:, :3], robot.data.default_inertia[ids, b].cpu(),
        payload, dist.height, dist.box_size)
    masses, coms, inertias = view.get_masses().clone(), view.get_coms().clone(), view.get_inertias().clone()
    masses[ids, b] = mass
    coms[ids, b, :3] = com
    inertias[ids, b] = inertia
    view.set_masses(masses, ids)
    view.set_coms(coms, ids)
    view.set_inertias(inertias, ids)          # last: PhysX re-derives the principal axes (CoM quaternion)
    env._payload[ids.to(env.device)] = payload.to(env.device)
    if hasattr(env, "_body_masses"):
        env._body_masses = view.get_masses().clone().to(env.device)


def set_trunk_payload(env, env_ids, dist: PayloadDistribution, body_name: str = "base"):
    """Startup event: each robot draws its own load once, for the whole training run."""
    n = env.scene.num_envs if env_ids is None else len(env_ids)
    apply_payload(env, env_ids, dist.sample(n), dist, body_name)

"""Goal task check in Isaac Sim (Phase 5, PHASE5_PLAN.md section 8):

    python tests/isaac_goal_check.py --headless

No policy: robots with zero action (default pose) and a forced stop, so only the physics of the
fold is seen. Checks, reading back from the simulation:
  1. the stress load: 12 kg on the trunk reads back as default + 12 kg in PhysX, and the standing
     contact forces carry it;
  2. the folded pose is inside the soft joint limits;
  3. trunk contact does not end the episode while lying, and does while not lying;
  4. prints trunk height, tilt, contacts and landing speed of the fold for each load and dead motor.
"""
import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from me5418_fault.env import CorridorEnv  # noqa: E402
from me5418_fault.env_cfg import OldRewardCurrL10EnvCfg  # noqa: E402
from me5418_fault.fault_model import JOINT_NAMES  # noqa: E402
from me5418_fault.payload import apply_payload  # noqa: E402
from me5418_fault.route import LIE_POSE, LIE_TILT, tilt_from_projected_gravity  # noqa: E402

failures = []


def check(ok, msg):
    if not ok:
        failures.append(msg)


def main():
    # healthy + each dead motor, at 0, 8 and 12 kg
    cases = [(kg, j) for kg in (0.0, 8.0, 12.0) for j in [-1] + list(range(12))]
    n = len(cases)
    cfg = OldRewardCurrL10EnvCfg()
    cfg.scene.num_envs = n
    cfg.seed = 7
    cfg.episode_length_s = 30.0
    cfg.events.push_robot = None
    cfg.events.base_external_force_torque = None
    cfg.frame_noise_level = 0.0
    base = CorridorEnv(cfg)
    dist = cfg.events.trunk_payload.params["dist"]
    payload = [[kg, 0.0, 0.0] for kg, _ in cases]
    apply_payload(base, None, payload, dist)
    b = base._robot.body_names.index("base")
    m = base._robot.root_physx_view.get_masses()[:, b]
    expect = base._robot.data.default_mass[:, b].cpu() + torch.tensor([p[0] for p in payload])
    check(torch.allclose(m, expect, rtol=1e-5), f"trunk mass read back {m.tolist()} != {expect.tolist()}")
    print(f"[load] trunk mass read back at 12 kg: {m[-1]:.3f} kg (default {base._robot.data.default_mass[-1, b]:.3f})")

    limits = base._robot.data.soft_joint_pos_limits[0, base._ids_joints_order].cpu()
    pose = torch.tensor(LIE_POSE)
    check(((pose >= limits[:, 0]) & (pose <= limits[:, 1])).all(), f"pose outside the soft limits: {limits.tolist()}")
    print("[pose] soft limits thigh", limits[4].tolist(), "calf", limits[8].tolist())

    base.set_goal_evaluation(joint=[c[1] for c in cases], alpha=[0.0] * n, onset=[2.0] * n, bearing=[0.0] * n, lie_down=True)
    base.reset()
    a = torch.zeros(n, 12, device=base.device)
    # stand for 3 s, force the stop by hand (as the abort rule would), then record the 4 s of the script
    fz = 0.0
    for k in range(150):
        base.step(a)
        if k >= 100:
            fz = fz + base._contact_sensor.data.net_forces_w[..., 2].sum(-1) / 50
    total = base._robot.root_physx_view.get_masses().sum(1).to(base.device)
    ratio = (fz / (total * 9.81))[[c[1] < 0 for c in cases]]
    print("[load] standing vertical force / (m g), healthy robots:", [round(x, 2) for x in ratio.tolist()])
    t0 = base._time_since_reset.clone()
    base.lie_reason[:] = LIE_TILT
    base.lie_t0[:] = t0
    first_v = torch.full((n,), float("nan"), device=base.device)
    prev_v = base._robot.data.root_link_lin_vel_w.norm(dim=-1).clone()
    resets = torch.zeros(n, dtype=torch.bool, device=base.device)
    for k in range(int(5.0 / base.step_dt)):
        _, _, term, _, _ = base.step(a)
        resets |= term
        new = base.trunk_contact & first_v.isnan()
        first_v[new] = prev_v[new]
        prev_v = base._robot.data.root_link_lin_vel_w.norm(dim=-1).clone()
    d = base._robot.data
    tilt = torch.rad2deg(tilt_from_projected_gravity(d.projected_gravity_b))
    speed = d.root_link_lin_vel_w.norm(dim=-1)
    q = d.joint_pos[:, base._ids_joints_order]
    print("\nkg  dead motor       height  tilt   speed  1st contact  trunk/hip  thigh q  calf q  fell")
    for i, (kg, j) in enumerate(cases):
        name = "none" if j < 0 else JOINT_NAMES[j].removesuffix("_joint")
        print(f"{kg:4.0f} {name:<14} {d.root_pos_w[i, 2]:6.3f} {tilt[i]:6.1f} {speed[i]:7.3f} {first_v[i]:9.2f} "
              f"{int(base.trunk_contact[i]):7d} {q[i, 4]:8.2f} {q[i, 8]:7.2f} {int(resets[i]):5d}")
    healthy = np.array([c[1] < 0 for c in cases])
    check(not resets.cpu().numpy()[healthy].any(), "a healthy fold ended the episode")
    # 3. contact ends the episode while not lying: stop lying and the robots already on the ground die
    base.lie_reason[:] = 0
    base.lie_t0[:] = float("inf")
    died, _ = base._get_dones()
    print(f"\n[termination] on the ground, not lying: {int(died.sum())}/{int(base.trunk_contact.sum())} robots with trunk/hip contact count as fallen")
    check(bool(died[base.trunk_contact].all()), "trunk contact outside the lie-down phase does not end the episode")
    print("\n".join(failures) if failures else "\nGOAL CHECK OK", flush=True)
    base.close()
    return 1 if failures else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    import os
    os._exit(code)

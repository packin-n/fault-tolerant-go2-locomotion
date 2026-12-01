"""Payload readback in Isaac Sim (Phase 4, PHASE4_PLAN.md section 9, first assumption):

    python tests/isaac_payload_check.py --headless

Builds the Phase 4 corridor configuration (CorridorEventCfg: leg masses x U(0.9, 1.1), trunk =
default trunk + sampled box) with 8 robots and checks, reading everything back from PhysX:
  1. the startup payload: trunk mass, CoM and inertia equal the combined values computed from the
     defaults (payload.combine_trunk_payload); the CoM quaternion PhysX derives is the principal-axes
     frame of that inertia; robots without a load have the default trunk exactly;
  2. the leg event changed only legs (ratios within 0.9-1.1) and did not overwrite the trunk;
  3. the base task's cached env._body_masses (com_support_polygon) and the articulation data's CoM equal
     what PhysX holds;
  4. apply_payload (used by the evaluation) sets the test loads L0-L4 and 8 kg, does not accumulate,
     and zero load restores the default trunk (the "old robot");
  5. physics sees the mass: standing still, the vertical contact forces add up to total mass x g,
     and the whole-robot CoM shifts with the load position by m * (dx, dy) / M_total.
"""
import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
app = AppLauncher(args).app

import torch  # noqa: E402
from isaaclab.utils.dict import class_to_dict  # noqa: E402

from me5418_fault.env import HiddenFaultEnv  # noqa: E402
from me5418_fault.env_cfg import CorridorGo2EnvCfg  # noqa: E402
from me5418_fault.payload import PayloadDistribution, apply_payload, combine_trunk_payload, quat_xyzw_to_matrix  # noqa: E402

N = 8
G = 9.81
failures = []


def check(ok, msg):
    if not ok:
        failures.append(msg)


def expected(robot, d_com, payload, dist, b):
    return combine_trunk_payload(robot.data.default_mass[:, b].cpu(), d_com[:, b, :3],
                                 robot.data.default_inertia[:, b].cpu(), payload.cpu(), dist.height, dist.box_size)


def readback(robot, b):
    v = robot.root_physx_view
    return v.get_masses()[:, b], v.get_coms()[:, b], v.get_inertias()[:, b]


def compare(robot, d_com, payload, dist, b, label):
    m_e, c_e, i_e = expected(robot, d_com, payload, dist, b)
    m, c, i = readback(robot, b)
    check(torch.allclose(m, m_e, rtol=1e-6), f"{label}: trunk mass {m.tolist()} != {m_e.tolist()}")
    check(torch.allclose(c[:, :3], c_e, atol=1e-6), f"{label}: trunk CoM differs by {(c[:, :3] - c_e).abs().max():.2e}")
    # PhysX re-derives the CoM quaternion as the principal axes of the written inertia
    R = quat_xyzw_to_matrix(c[:, 3:7].double())
    D = R.transpose(-1, -2) @ i.double().reshape(-1, 3, 3) @ R
    off = (D - torch.diag_embed(torch.diagonal(D, dim1=-2, dim2=-1))).abs().max()
    check(off < 1e-4 * D.abs().max(), f"{label}: CoM quaternion is not the principal-axes frame (off-diagonal {off:.2e})")
    check(torch.allclose(i, i_e, rtol=1e-5, atol=1e-8), f"{label}: trunk inertia differs by {(i - i_e).abs().max():.2e}")
    return m, c, i


def stand(base, steps=200):
    """Zero action (default pose) for `steps` control steps. Returns, averaged over the last 0.5 s, the
    vertical contact force on the feet and on all bodies, and at the end the robot CoM and trunk height."""
    fz_feet, fz_all = [], []
    for t in range(steps):
        base.step(torch.zeros(N, 12, device=base.device))
        if t >= steps - 25:
            f = base._contact_sensor.data.net_forces_w[..., 2]
            fz_feet.append(f[:, base._feet_contact_sensor_ids].sum(-1)); fz_all.append(f.sum(-1))
    fz = torch.stack(fz_feet).mean(0)
    base.fz_all = torch.stack(fz_all).mean(0)
    d = base._robot.data
    masses = base._robot.root_physx_view.get_masses().to(base.device)
    com_w = (d.body_com_pos_w * masses[..., None]).sum(1) / masses.sum(1, keepdim=True)
    # robot CoM in the trunk's yaw frame, relative to the trunk origin
    rel = com_w - d.root_pos_w
    yaw = torch.atan2(2 * (d.root_quat_w[:, 0] * d.root_quat_w[:, 3] + d.root_quat_w[:, 1] * d.root_quat_w[:, 2]),
                      1 - 2 * (d.root_quat_w[:, 2] ** 2 + d.root_quat_w[:, 3] ** 2))
    c, s = torch.cos(yaw), torch.sin(yaw)
    rel_h = torch.stack((c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]), -1)
    return fz, rel_h, d.root_pos_w[:, 2]


def main():
    cfg = CorridorGo2EnvCfg()
    cfg.scene.num_envs = N
    cfg.seed = 7
    cfg.sim.device = args.device if args.device else cfg.sim.device
    # deterministic standing check: no pushes, reset forces or PD-gain offsets, no sensor noise
    cfg.events.push_robot = None
    cfg.events.base_external_force_torque = None
    cfg.events.actuator_gains = None
    cfg.frame_noise_level = 0.0
    try:
        class_to_dict(cfg)                       # train.py dumps the config with this
    except Exception as e:                       # noqa: BLE001
        failures.append(f"config cannot be serialised: {e!r}")
    base = HiddenFaultEnv(cfg)
    base.set_evaluation_episodes(joint=[-1] * N, alpha=[1.0] * N, onset=[0.0] * N, commands=[[0.0, 0.0, 0.0]] * N)
    base.reset()
    robot = base._robot
    dist: PayloadDistribution = cfg.events.trunk_payload.params["dist"]
    b = robot.body_names.index("base")
    d_com = base._payload_default_com
    torch.set_printoptions(precision=4, sci_mode=False, linewidth=140)

    print("bodies:", robot.body_names)
    print(f"default trunk: mass {robot.data.default_mass[0, b]:.4f} kg, CoM {d_com[0, b, :3].tolist()} "
          f"(quat xyzw {d_com[0, b, 3:7].tolist()})")
    print("default trunk inertia (about CoM, CoM frame):\n", robot.data.default_inertia[0, b].reshape(3, 3))
    print(f"default whole robot: {robot.data.default_mass[0].sum():.3f} kg")

    # 1-3. startup ------------------------------------------------------------------------------
    p = base._payload.cpu()
    print("\n[startup] sampled payload (mass kg, dx m, dy m):\n", p)
    m, c, i = compare(robot, d_com, p, dist, b, "startup")
    print("[startup] trunk mass read back:", m)
    print("[startup] trunk CoM read back (x, y, z):\n", c[:, :3])
    empty = (p[:, 0] == 0)
    if empty.any():
        check(torch.equal(m[empty], robot.data.default_mass[empty, b].cpu()), "empty robot: trunk mass not default")
        check(torch.equal(i[empty], robot.data.default_inertia[empty, b].cpu()), "empty robot: inertia not default")
    legs = [k for k in range(robot.num_bodies) if k != b]
    ratio = robot.root_physx_view.get_masses()[:, legs] / robot.data.default_mass[:, legs].cpu()
    print(f"[startup] other bodies mass / default: {ratio.min():.4f} - {ratio.max():.4f}")
    check(ratio.min() >= 0.9 - 1e-6 and ratio.max() <= 1.1 + 1e-6, "leg mass ratio outside 0.9-1.1")
    check((ratio - 1).abs().max() > 0.01, "leg masses were not randomized")
    check(torch.allclose(base._body_masses.cpu(), robot.root_physx_view.get_masses()), "env._body_masses stale")
    check(torch.allclose(robot.data.body_com_pos_b[:, b].cpu(), c[:, :3], atol=1e-6),
          "articulation data body_com_pos_b does not show the payload CoM")
    total = robot.root_physx_view.get_masses().sum(1)
    print("[startup] whole-robot mass:", total)

    # 4. evaluation loads ------------------------------------------------------------------------
    tests = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [6.0, 0.0, 0.0], [6.0, 0.06, 0.04],
                          [6.0, -0.06, -0.04], [8.0, 0.0, 0.0], [6.0, 0.06, 0.04], [0.0, 0.05, 0.05]])
    names = ["L0", "L1 3kg", "L2 6kg", "L3 6kg FL", "L4 6kg RR", "8kg", "L3 again", "0kg off"]
    apply_payload(base, None, tests, dist)
    apply_payload(base, None, tests, dist)     # twice: must not accumulate
    m, c, i = compare(robot, d_com, tests, dist, b, "apply_payload")
    check(torch.allclose(base._body_masses.cpu(), robot.root_physx_view.get_masses()), "env._body_masses not refreshed")
    for k in (0, 7):
        # PhysX stores principal moments + axes and rebuilds the 3x3 inertia on read: float round-off only
        dm = (m[k] - robot.data.default_mass[k, b].cpu()).abs()
        dc = (c[k, :3] - d_com[k, b, :3]).abs().max()
        di = (i[k] - robot.data.default_inertia[k, b].cpu()).abs().max()
        dq = (c[k, 3:7] * d_com[k, b, 3:7]).sum().abs()          # |<q, q_default>| = 1 for the same rotation
        print(f"[apply_payload] {names[k]} vs default trunk: |dm| {dm:.1e} kg, |dCoM| {dc:.1e} m, "
              f"|dI| {di:.1e} kg m^2, |<q, q0>| {dq:.7f}")
        check(dm < 1e-6 and dc < 1e-7 and di < 1e-7 and dq > 1 - 1e-6, f"{names[k]}: zero load is not the default trunk")
    print("\n[apply_payload] load        trunk kg   CoM x      CoM y      CoM z      Ixx      Iyy      Izz")
    for k, nm in enumerate(names):
        I = i[k].reshape(3, 3)
        print(f"  {nm:<11} {m[k]:9.4f} {c[k, 0]:10.4f} {c[k, 1]:10.4f} {c[k, 2]:10.4f} "
              f"{I[0, 0]:8.4f} {I[1, 1]:8.4f} {I[2, 2]:8.4f}")

    # 5. physics -------------------------------------------------------------------------------
    base.reset()
    fz, rel_h, height = stand(base)
    total = robot.root_physx_view.get_masses().sum(1).to(base.device)
    print("\n[physics, 4 s standing, default pose] load   robot kg  feet Fz/(m g)  all-body Fz/(m g)  "
          "robot CoM x, y rel. trunk  trunk height")
    for k, nm in enumerate(names):
        print(f"  {nm:<11} {total[k]:9.3f} {fz[k] / (total[k] * G):13.3f} {base.fz_all[k] / (total[k] * G):18.3f} "
              f"{rel_h[k, 0]:13.4f} {rel_h[k, 1]:8.4f} {height[k]:12.3f}")
    f = base._contact_sensor.data.net_forces_w[..., 2]
    names_c = base._contact_sensor.body_names
    for k, nm in enumerate(names):
        touching = [f"{names_c[j]} {f[k, j] / (total[k] * G):.2f}" for j in range(f.shape[1])
                    if f[k, j] > 1.0 and not names_c[j].endswith("_foot")]
        if touching:
            print(f"  {nm}: non-foot bodies carrying weight (fraction of m g): {', '.join(touching)}")
    ratio_fz = base.fz_all / (total * G)
    check(((ratio_fz - 1).abs() < 0.03).all(), f"contact forces do not carry the robot's weight: {ratio_fz.tolist()}")
    # the CoM shift of an off-centre 6 kg load vs the centred one: expected m * (dx, dy) / M_total, within 50 %
    for k in (3, 4):
        exp_shift = tests[k, 0] * tests[k, 1:3] / total[k].cpu()
        got = (rel_h[k] - rel_h[2]).cpu()
        check(((got - exp_shift).abs() <= 0.5 * exp_shift.abs()).all(),
              f"{names[k]}: robot CoM shift {got.tolist()} vs expected {exp_shift.tolist()}")
        print(f"  {names[k]}: robot CoM shift vs centred 6 kg {[round(x, 4) for x in got.tolist()]}, "
              f"expected {[round(x, 4) for x in exp_shift.tolist()]}")

    print("\n".join(failures) if failures else "\nPAYLOAD CHECK OK", flush=True)
    base.close()
    return 1 if failures else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    import os
    os._exit(code)

"""Check of the R1, R2 and C1 reward changes in Isaac Sim (Phase 5, PHASE5_PLAN.md section 7):

    python tests/isaac_reward_check.py --headless        # R2, which holds R1's changes
    python tests/isaac_reward_check.py --c1 --headless

No policy: robots with zero action, healthy or with one dead motor. The reward is called once more by
hand after a control step, so its state is known. Checks, reading back from the simulation:
  1. the logged terms add up to the returned reward;
  2. speed and yaw tracking carry no gain after a fault, while the base task's own term does (C1: they keep it);
  3. the contact penalty is -2 per second exactly when a leg with a dead calf touches the ground,
     and 0 with a healthy leg or another dead motor;
  4. the fall penalty is -10 once, only for a robot marked as fallen (C1: no fall penalty).
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--c1", action="store_true", help="check run C1 instead of R2")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
app = AppLauncher(args).app

import torch  # noqa: E402
from me5418_fault.base import custom_rewards  # noqa: E402

from me5418_fault.env import CorridorEnv  # noqa: E402
from me5418_fault.env_cfg import OldRewardCurrL10C1EnvCfg, OldRewardCurrL10R2EnvCfg  # noqa: E402
from me5418_fault.fault_model import JOINT_NAMES  # noqa: E402

failures = []


def check(ok, msg):
    print(("ok   " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        failures.append(msg)


def main():
    # healthy, then each dead motor
    joints = [-1] + list(range(12))
    n = len(joints)
    cfg = OldRewardCurrL10C1EnvCfg() if args.c1 else OldRewardCurrL10R2EnvCfg()
    cfg.scene.num_envs = n
    cfg.seed = 7
    cfg.episode_length_s = 30.0
    cfg.events.push_robot = None
    cfg.frame_noise_level = 0.0
    base = CorridorEnv(cfg)
    dev = base.device
    base.set_corridor_evaluation(joint=joints, alpha=[0.0] * n, onset=[0.2] * n)
    base.reset()
    a = torch.zeros(n, 12, device=dev)
    for _ in range(30):         # past the onset; early enough that collapsing robots have not been reset
        base.step(a)
    dt = base.step_dt
    is_calf = torch.tensor([j >= 0 and "calf" in JOINT_NAMES[j] for j in joints], device=dev)
    faulty = torch.tensor([j >= 0 for j in joints], device=dev)

    before = {k: v.clone() for k, v in base._episode_sums.items()}
    reward = base._get_rewards()
    delta = {k: base._episode_sums[k] - before[k] for k in before}
    check(torch.allclose(sum(delta.values()), reward, atol=1e-5), "logged terms add up to the reward")

    d = base._robot.data
    speed = torch.exp(-torch.sum(torch.square(base._commands[:, :2] - d.root_lin_vel_b[:, :2]), dim=1) / 0.05)
    yaw = torch.exp(-torch.square(base._commands[:, 2] - d.root_ang_vel_b[:, 2]) / 0.25)
    base_term = custom_rewards.track_lin_vel_xy_exp(base)
    # a robot that collapsed and was reset is back before its onset, so the fault status decides, not `faulty`
    active = base.effectiveness.min(dim=1)[0] < cfg.fault_failed_threshold
    print("time since reset:", [round(v, 2) for v in base._time_since_reset.tolist()])
    print("fault active:", active.int().tolist(), "base term / kernel:", [round(v, 3) for v in (base_term / speed).tolist()])
    check(active[0].item() is False and active.sum() >= 6, "the fault is active in most faulty robots, not the healthy one")
    target = torch.where(active, 1.5, 1.0) * speed
    check(torch.allclose(base_term, target, atol=1e-5), "the base task's own speed term keeps x1.5 after a fault")
    if args.c1:
        check(torch.allclose(delta["track_lin_vel_xy_exp"], base_term * cfg.lin_vel_reward_scale * dt, atol=1e-5),
              "speed tracking keeps the base task's gain")
        check(torch.allclose(delta["track_ang_vel_z_exp"], custom_rewards.track_ang_vel_z_exp(base) * cfg.yaw_rate_reward_scale * dt, atol=1e-5),
              "yaw tracking keeps the base task's gain")
    else:
        check(torch.allclose(delta["track_lin_vel_xy_exp"], speed * cfg.lin_vel_reward_scale * dt, atol=1e-5),
              "speed tracking has no gain, faulty or not")
        check(torch.allclose(delta["track_ang_vel_z_exp"], yaw * cfg.yaw_rate_reward_scale * dt, atol=1e-5),
              "yaw tracking has no gain, faulty or not")

    # the contact rule, recomputed from the sensor for the failed leg alone
    hist = base._contact_sensor.data.net_forces_w_history
    touching = lambda ids: hist[:, :, ids].norm(dim=-1).max(dim=1)[0] > 1.0
    leg = touching(base._feet_contact_sensor_ids) | touching(base._calf_contact_sensor_ids) | touching(base._thigh_contact_sensor_ids)
    expected = torch.zeros(n, device=dev)
    for i, j in enumerate(joints):
        if j >= 0 and "calf" in JOINT_NAMES[j]:
            expected[i] = -2.0 * dt * leg[i, ["FL", "FR", "RL", "RR"].index(JOINT_NAMES[j].split("_")[0])].float()
    check(torch.allclose(delta["dead_calf_contact"], expected, atol=1e-6), "contact penalty as recomputed from the sensor")
    check((delta["dead_calf_contact"][~is_calf] == 0).all(), "no contact penalty without a dead calf")
    check((delta["dead_calf_contact"][is_calf] < 0).any(), "contact penalty does fire with a dead calf")
    print("contact penalty per second, dead calves:", (delta["dead_calf_contact"][is_calf] / dt).tolist())
    if args.c1:
        check("fall_penalty" not in base._episode_sums, "no fall penalty term")
    else:
        check(not base.reset_terminated[0] and (delta["fall_penalty"][~base.reset_terminated] == 0).all(), "no fall penalty when standing")

        base.reset_terminated[:] = False
        base.reset_terminated[0] = True
        before = base._episode_sums["fall_penalty"].clone()
        base._get_rewards()
        change = base._episode_sums["fall_penalty"] - before
        check(abs(change[0].item() + 10.0) < 1e-6 and (change[1:] == 0).all(), "fall penalty -10 once, for the fallen robot only")
        base.reset_terminated[:] = False

    print("RESULT:", "ALL PASSED" if not failures else f"{len(failures)} FAILED", flush=True)
    return 1 if failures else 0


code = main()
sys.stdout.flush()
os._exit(code)      # app.close() can hang after the output, as in scripts/reward_probe.py

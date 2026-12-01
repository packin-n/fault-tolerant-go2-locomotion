"""Physics check of the fault model inside Isaac Lab (needs Isaac Sim; run locally or in pbs/smoke.pbs).

    python tests/isaac_fault_check.py --headless

Four robots hold the standing pose (zero action) on the oracle task:
    env 0 healthy | env 1 FL thigh alpha 0 from 0.5 s | env 2 FL thigh alpha 0.5 from 0.5 s | env 3 RL calf alpha 0 from 0 s
Checks: the faulty joint's applied torque is exactly zero after onset and not before; at the faulty
joint applied / motor torque equals alpha (1, 0, 0.5); the dead thigh sags more than the healthy one;
the oracle input shows the effectiveness;
the observation frame is the robot state in the task's joint order; commands stay fixed.
"""
import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import me5418_fault.tasks  # noqa: E402,F401
from me5418_fault.fault_model import joint_index  # noqa: E402

TASK = "ME5418-Go2-Flat-P4-Oracle"
FLT, RLC = joint_index("FL", "thigh"), joint_index("RL", "calf")


def main():
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=4)
    # deterministic check: no pushes, no random reset force or PD-gain offsets
    cfg.events.push_robot = None
    cfg.events.base_external_force_torque = None
    cfg.events.actuator_gains = None
    cfg.frame_noise_level = 0.0
    env = gym.make(TASK, cfg=cfg)
    base = env.unwrapped
    cmds = [[0.0, 0.0, 0.0]] * 4
    base.set_evaluation_episodes(joint=[-1, FLT, FLT, RLC], alpha=[1.0, 0.0, 0.5, 0.0], onset=[0.0, 0.5, 0.5, 0.0],
                                 commands=cmds)
    obs, _ = env.reset()
    ids = base._ids_joints_order
    dt = base.step_dt
    q_flt, ratios = [], []
    thigh = base._robot.actuators["thigh"]
    col = int(base._leg_columns["thigh"][0])                        # FL column of the thigh actuator
    failures = []
    for t in range(100):                                           # 2 s
        obs, _, term, trunc, _ = env.step(torch.zeros(4, 12, device=base.device))
        tau = base._robot.data.applied_torque[:, ids]
        time = (t + 1) * dt
        if t < 20 and tau[1, FLT].abs() < 1e-6:
            failures.append(f"t={time:.2f}: FL thigh torque already zero before onset")
        if t > 26:
            if tau[1, FLT].abs() > 1e-6:
                failures.append(f"t={time:.2f}: dead FL thigh still applies {tau[1, FLT]:.3f} Nm")
            if tau[3, RLC].abs() > 1e-6:
                failures.append(f"t={time:.2f}: dead RL calf applies {tau[3, RLC]:.3f} Nm")
            if tau[0, FLT].abs() < 1e-6:
                failures.append(f"t={time:.2f}: healthy FL thigh applies no torque")
            eff = obs["policy"][:, 45:57]
            if not (eff[1, FLT] == 0 and eff[2, FLT] == 0.5 and eff[0].eq(1).all()):
                failures.append(f"t={time:.2f}: oracle input wrong: {eff[:3, FLT].tolist()}")
        if t > 26:
            motor = thigh.computed_effort[:3, col].clamp(-thigh.effort_limit[:3, col], thigh.effort_limit[:3, col])
            if motor.abs().min() > 0.2:                             # ratio is only meaningful for real torque
                ratios.append(thigh.applied_effort[:3, col] / motor)
        q_flt.append(base._robot.data.joint_pos[:, ids[FLT]] - base._robot.data.default_joint_pos[:, ids[FLT]])
        if term.any():
            failures.append(f"t={time:.2f}: env(s) {torch.nonzero(term).flatten().tolist()} fell while standing")
            break
    # settled deviation over the last 0.5 s (the maximum is dominated by every robot landing from
    # its 0.4 m spawn height before any fault starts)
    sag = torch.stack(q_flt)[-25:].abs().mean(0)
    frame = base.clean_frame
    d = base._robot.data
    if not torch.allclose(frame[:, 9:21], (d.joint_pos - d.default_joint_pos)[:, ids], atol=1e-5):
        failures.append("frame joint offsets do not match the robot state")
    if not torch.allclose(frame[:, 6:9], torch.tensor(cmds, device=base.device)):
        failures.append(f"commands not fixed: {frame[:, 6:9].tolist()}")
    if not sag[1] > sag[0]:
        failures.append(f"dead FL thigh does not sag more than the healthy one: {sag.tolist()}")
    if not ratios:
        failures.append("no step with enough thigh torque to check applied / motor torque")
    else:
        r = torch.stack(ratios)
        expected = torch.tensor([1.0, 0.0, 0.5], device=r.device)
        if not torch.allclose(r, expected.expand_as(r), atol=1e-4):
            failures.append(f"applied / motor torque at the FL thigh is {r.mean(0).tolist()}, expected [1, 0, 0.5]")
        print(f"applied / motor torque at the FL thigh (healthy, dead, half): {[round(x, 4) for x in r.mean(0).tolist()]} "
              f"over {len(ratios)} steps")
    print(f"FL thigh settled deviation (rad): healthy {sag[0]:.3f}, alpha 0.5 {sag[2]:.3f}, alpha 0 {sag[1]:.3f}")
    print("\n".join(failures) if failures else "FAULT CHECK OK", flush=True)
    env.close()
    return 1 if failures else 0


if __name__ == "__main__":
    code = main()
    # app.close() ends the process with status 0, so exit with the check's own status first
    sys.stdout.flush()
    import os
    os._exit(code)

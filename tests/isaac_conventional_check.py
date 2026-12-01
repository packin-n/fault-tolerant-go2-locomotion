"""Isaac check of the conventional baseline:  python tests/isaac_conventional_check.py --headless [--set key=value ...]

Flat ground, no load, 256 robots, 15 s at 0.25 m/s straight ahead: half healthy, half with one motor dead (alpha 0)
from 4 s, the 12 motors in turn. Checks the forward kinematics against the simulator's foot positions, then prints
how many robots are still up and how they walk. `--set period=0.35` etc. overrides TrotController's settings.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--set", nargs="*", default=[])
parser.add_argument("--seconds", type=float, default=15.0)
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
app = AppLauncher(args).app

import torch  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse  # noqa: E402

from me5418_fault.conventional import SIDE, TrotController, leg_fk, to_legs  # noqa: E402
from me5418_fault.env import CorridorEnv  # noqa: E402
from me5418_fault.env_cfg import OldRewardCurrL10EnvCfg  # noqa: E402
from me5418_fault.fault_model import JOINT_NAMES  # noqa: E402
from me5418_fault.payload import apply_payload  # noqa: E402

N = 256


def main():
    cfg = OldRewardCurrL10EnvCfg()
    cfg.scene.num_envs = N
    cfg.seed = 0
    env = CorridorEnv(cfg)
    joint = [-1 if i < N // 2 else (i - N // 2) % 12 for i in range(N)]
    env.set_corridor_evaluation(joint=joint, alpha=[0.0] * N, onset=[4.0] * N, speed=0.25)
    apply_payload(env, None, torch.zeros(N, 3), cfg.events.trunk_payload.params["dist"])
    env.reset()
    kw = {k: float(v) for k, v in (s.split("=") for s in args.set)}
    ctrl = TrotController(N, env.device, **kw)
    d = env._robot.data
    side = torch.tensor(SIDE, device=env.device)
    alive = torch.ones(N, dtype=torch.bool, device=env.device)
    fell_t = torch.full((N,), float("nan"), device=env.device)
    vx, hgt, steps = torch.zeros(N, device=env.device), torch.zeros(N, device=env.device), torch.zeros(N, device=env.device)
    fk_err = 0.0
    T = int(args.seconds / env.step_dt)
    for t in range(T):
        if t == 5:
            feet_w = d.body_pos_w[:, env._feet_ids_robot] - d.root_pos_w.unsqueeze(1)
            feet_b = torch.stack([quat_apply_inverse(d.root_quat_w, feet_w[:, k]) for k in range(4)], 1)
            fk = ctrl.hip + leg_fk(to_legs(d.joint_pos[:, env._ids_joints_order]), side)
            fk_err = (feet_b - fk).norm(dim=-1).max().item()
        a = ctrl.act(env)
        _, _, term, _, _ = env.step(a)
        done = term & alive
        fell_t[done] = (t + 1) * env.step_dt
        alive &= ~term
        ctrl.reset(torch.nonzero(term).squeeze(-1))
        vx += d.root_lin_vel_b[:, 0] * alive
        hgt += (d.root_pos_w[:, 2] - env._terrain.env_origins[:, 2]) * alive
        steps += alive.float()
    h = torch.tensor(joint, device=env.device) < 0
    print(f"FK vs simulator feet: max error {fk_err * 1000:.1f} mm")
    print(f"settings {kw}")
    print(f"healthy: up {alive[h].float().mean():.2f}, forward speed {(vx[h] / steps[h].clamp(min=1)).mean():.3f} m/s, "
          f"trunk height {(hgt[h] / steps[h].clamp(min=1)).mean():.3f} m, first fall {fell_t[h].nanmean() if (~alive[h]).any() else float('nan'):.1f} s")
    for j in range(12):
        m = torch.tensor(joint, device=env.device) == j
        print(f"  dead {JOINT_NAMES[j]:15s}: up {alive[m].float().mean():.2f}, speed {(vx[m] / steps[m].clamp(min=1)).mean():.3f}, "
              f"height {(hgt[m] / steps[m].clamp(min=1)).mean():.3f}, mean fall time {fell_t[m].nanmean().item():.1f} s")
    env.close()


if __name__ == "__main__":
    main()
    app.close()

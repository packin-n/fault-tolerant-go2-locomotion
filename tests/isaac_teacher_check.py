"""Isaac check of run T1's privileged policy input:  python tests/isaac_teacher_check.py --headless

Robots stand on the base task's rough-blind terrain with zero actions. Checked on the Rough-L10-Teacher task:
  1. the policy observation has 45 + 12 + 3 + 3 + 169 = 232 entries, and Rough-L10's still has 45;
  2. the entries after the frame equal the true effectiveness, the scaled load and the base linear velocity;
  3. the height scan is finite and inside [-1, 1]; on the flat tiles all rays agree with the trunk height
     above the tile (sensor height - 0.5 m), on the bumpy tiles the rays differ (stairs and slope tiles
     have a flat platform at the spawn point, so they are not used here).
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
app = AppLauncher(args).app

import torch  # noqa: E402

from me5418_fault.env import CorridorEnv  # noqa: E402
from me5418_fault.env_cfg import RoughL10EnvCfg, RoughL10TeacherEnvCfg  # noqa: E402
from me5418_fault.terrain import TEACHER_PAYLOAD_SCALE  # noqa: E402

N = 400
failures = []


def check(ok, msg):
    if not ok:
        failures.append(msg)


def main():
    check(RoughL10EnvCfg().observation_space == 45, "Rough-L10's observation changed")
    cfg = RoughL10TeacherEnvCfg()
    cfg.scene.num_envs = N
    cfg.seed = 0
    check(cfg.observation_space == 232, f"teacher observation space {cfg.observation_space}, expected 232")
    env = CorridorEnv(cfg)
    obs, _ = env.reset()
    zero = torch.zeros(N, 12, device=env.device)
    for _ in range(150):                                  # 3 s: faults with an early onset are active
        obs, *_ = env.step(zero)
    p = obs["policy"]
    check(p.shape == (N, 232), f"policy observation shape {tuple(p.shape)}")
    check(obs["critic"].shape[1] == cfg.state_space, "critic observation does not match state_space")
    eff, load, vel, scan = p[:, 45:57], p[:, 57:60], p[:, 60:63], p[:, 63:]
    check(torch.equal(eff, env.effectiveness), "effectiveness input differs from the applied effectiveness")
    check((eff < 1.0).any().item(), "no active fault among the robots (test too short?)")
    scale = torch.tensor(TEACHER_PAYLOAD_SCALE, device=env.device)
    check(torch.allclose(load, env._payload * scale), "load input wrong")
    check(load[:, 0].max().item() <= 1.0 + 1e-6 and load[:, 0].max().item() > 0.5, "load mass input not in (0.5, 1]")
    check(torch.allclose(vel, env._robot.data.root_lin_vel_b), "velocity input wrong")
    check(torch.isfinite(scan).all().item() and scan.abs().max().item() <= 1.0, "scan not finite or outside [-1, 1]")
    cols = env.terrain_columns
    kind = [cols[c] for c in env._terrain.terrain_types.tolist()]
    flat = torch.tensor([k == "flat" for k in kind], device=env.device)
    bumps = torch.tensor([k == "random_rough" for k in kind], device=env.device)
    height = env._robot.data.root_link_pos_w[:, 2] - env._terrain.env_origins[:, 2]
    spread = scan.max(1)[0] - scan.min(1)[0]
    err = (scan[flat].mean(1) - (height[flat] - 0.5)).abs().max().item()
    print(f"flat tiles: {int(flat.sum())} robots, ray spread max {spread[flat].max().item():.4f} m, "
          f"|scan - (height - 0.5)| max {err:.4f} m, trunk height mean {height[flat].mean().item():.3f} m")
    print(f"bumpy tiles: {int(bumps.sum())} robots, ray spread mean {spread[bumps].mean().item():.3f} m, "
          f"min {spread[bumps].min().item():.3f} m")
    print(f"faulty robots {int((eff < 1.0).any(1).sum())} of {N}, load input max {load[:, 0].max().item():.2f}, "
          f"|velocity| mean {vel.norm(dim=1).mean().item():.3f} m/s")
    check(spread[flat].max().item() < 5e-3 and err < 5e-3, "scan on flat tiles does not match the trunk height")
    check(spread[bumps].min().item() > 0.01, "scan on bumpy tiles is flat")
    env.close()


if __name__ == "__main__":
    main()
    print("FAILED:\n  " + "\n  ".join(failures) if failures else "teacher input check passed", flush=True)
    app.close()

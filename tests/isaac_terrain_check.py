"""Rough-ground readback in Isaac Sim (run E1, PHASE4_TERRAIN_PLAN.md section 5, step 1):

    python tests/isaac_terrain_check.py --headless [--seed 0]

Builds the E1 configuration (ME5418-Go2-Corridor-Rough-OldReward-Curr: the base task's rough-blind
terrain, fixed generator seed) with 1000 robots and checks:
  1. the tile grid: 10 levels x 20 columns laid out as terrain.terrain_columns says; the config
     serialises (train.py dumps it);
  2. training placement over 4 resets: faulty episodes only on levels 0-4, healthy ones on all 10;
     every robot at its tile's origin (x, y), default height above it, the base task's random yaw kept;
  3. standing still for 0.5 s on the tiles: the ground under the trunk is near the tile origin, the
     trunk stands at a normal height, almost no robot falls;
  4. evaluation pinning (set_terrain_evaluation): each robot on the requested column and level;
  5. a checksum of the tile origins, to compare between processes with different simulation seeds
     (training uses seed 0, the evaluation 42): the tiles must be identical.
"""
import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
app = AppLauncher(args).app

import torch  # noqa: E402
from isaaclab.utils.dict import class_to_dict  # noqa: E402

from me5418_fault.env import CorridorEnv  # noqa: E402
from me5418_fault.env_cfg import CorridorRoughOldRewardCurrEnvCfg  # noqa: E402
from me5418_fault.route import yaw_from_quat_wxyz  # noqa: E402
from me5418_fault.terrain import ROUGH_TEST_GROUPS, ROUGH_TEST_LEVELS, first_column, terrain_columns  # noqa: E402

N = 1000
failures = []


def check(ok, msg):
    if not ok:
        failures.append(msg)


def placement(base, label):
    t, d = base._terrain, base._robot.data
    origin = t.env_origins
    xy_err = (d.root_link_pos_w[:, :2] - origin[:, :2]).abs().max().item()
    dz = d.root_link_pos_w[:, 2] - origin[:, 2] - d.default_root_state[:, 2]
    check(xy_err < 1e-3, f"{label}: robot not at its tile origin (xy error {xy_err:.2e} m)")
    check(dz.abs().max().item() < 1e-3, f"{label}: spawn height off by {dz.abs().max().item():.2e} m")
    print(f"[{label}] max |xy - tile origin| {xy_err:.1e} m, max |z - origin z - default z| {dz.abs().max().item():.1e} m")


def main():
    cfg = CorridorRoughOldRewardCurrEnvCfg()
    cfg.scene.num_envs = N
    cfg.seed = args.seed
    try:
        class_to_dict(cfg)
    except Exception as e:                       # noqa: BLE001
        failures.append(f"config cannot be serialised: {e!r}")
    base = CorridorEnv(cfg)
    t = base._terrain
    gen = t.cfg.terrain_generator
    torch.set_printoptions(precision=3, sci_mode=False, linewidth=140)

    # 1. grid ---------------------------------------------------------------------------------
    print(f"terrain: {gen.num_rows} levels x {gen.num_cols} columns, tile {gen.size}, seed {gen.seed}, "
          f"max_terrain_level {t.max_terrain_level}")
    print("columns:", base.terrain_columns)
    check(base.rough and t.max_terrain_level == 10 and gen.num_cols == 20, "unexpected terrain grid")
    check(base.terrain_columns == terrain_columns({k: v.proportion for k, v in gen.sub_terrains.items()}, 20),
          "column layout")
    check(tuple(t.terrain_origins.shape) == (10, 20, 3), f"terrain_origins shape {tuple(t.terrain_origins.shape)}")
    print(f"tile origin checksum: {t.terrain_origins.sum().item():.6f} (abs {t.terrain_origins.abs().sum().item():.6f})")

    # 2. training placement over several resets ---------------------------------------------------
    lv_f, lv_h, yaw = [], [], []
    for k in range(4):
        base.reset()
        has = base._fault.has_fault
        lv_f.append(t.terrain_levels[has].clone()); lv_h.append(t.terrain_levels[~has].clone())
        yaw.append(yaw_from_quat_wxyz(base._robot.data.root_link_quat_w).clone())
        placement(base, f"train reset {k}")
    lv_f, lv_h, yaw = torch.cat(lv_f), torch.cat(lv_h), torch.cat(yaw)
    print(f"[train] faulty episodes {len(lv_f)}: levels {torch.bincount(lv_f, minlength=10).tolist()}")
    print(f"[train] healthy episodes {len(lv_h)}: levels {torch.bincount(lv_h, minlength=10).tolist()}")
    check(lv_f.max().item() <= 4, f"faulty episode on level {lv_f.max().item()}")
    check(set(lv_h.unique().tolist()) == set(range(10)), "healthy episodes do not cover all levels")
    print(f"[train] spawn yaw std {yaw.std().item():.2f} rad (uniform: 1.81)")
    check(yaw.std().item() > 1.4, "spawn yaw not random")
    types = torch.bincount(t.terrain_types, minlength=20).tolist()
    print(f"[train] robots per column: {types}")

    # 3. stand still for 0.5 s ------------------------------------------------------------------------
    hs = base._height_scanner
    ground = hs.data.ray_hits_w[..., 2].nan_to_num(0.0).mean(1)
    gap = (ground - t.env_origins[:, 2]).abs()
    print(f"[stand] |ground under trunk - tile origin z|: median {gap.median().item():.3f} m, "
          f"95 % {gap.quantile(0.95).item():.3f} m, max {gap.max().item():.3f} m")
    check(gap.quantile(0.95).item() < 0.05, "robots do not spawn on their tile's platform")
    falls = torch.zeros(N, dtype=torch.bool, device=base.device)
    for _ in range(25):
        base.step(torch.zeros(N, 12, device=base.device))
        falls |= base.reset_terminated
    h = base.trunk_height
    print(f"[stand] after 0.5 s: trunk height above ground median {h.median().item():.3f} m "
          f"(5-95 %: {h.quantile(0.05).item():.3f}-{h.quantile(0.95).item():.3f}), falls {falls.float().mean().item():.3f}")
    check(falls.float().mean().item() < 0.02, "robots fall while standing on their tiles")
    check(0.2 < h.median().item() < 0.45, "trunk height above ground implausible")

    # 4. evaluation pinning ---------------------------------------------------------------------------
    groups = list(ROUGH_TEST_GROUPS)
    col = [first_column(base.terrain_columns, ROUGH_TEST_GROUPS[groups[i % 5]]) for i in range(N)]
    lev = [ROUGH_TEST_LEVELS[(i // 5) % 2] for i in range(N)]
    base.set_corridor_evaluation(joint=[-1] * N, alpha=[1.0] * N, onset=[3.0] * N)
    base.set_terrain_evaluation(col, lev)
    base.reset()
    col_t, lev_t = torch.tensor(col, device=base.device), torch.tensor(lev, device=base.device)
    check(torch.equal(t.terrain_types, col_t) and torch.equal(t.terrain_levels, lev_t), "evaluation tiles not set")
    check(torch.allclose(t.env_origins, t.terrain_origins[lev_t, col_t]), "evaluation origins")
    placement(base, "eval")
    for g in groups:
        c = first_column(base.terrain_columns, ROUGH_TEST_GROUPS[g])
        print(f"[eval] {g:<11} -> column {c:2d} ({ROUGH_TEST_GROUPS[g]}), origin z at levels 2 / 4: "
              f"{t.terrain_origins[2, c, 2].item():+.3f} / {t.terrain_origins[4, c, 2].item():+.3f} m")

    print("\n".join(failures) if failures else "\nTERRAIN CHECK OK", flush=True)
    base.close()
    return 1 if failures else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    import os
    os._exit(code)

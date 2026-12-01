"""Evaluate one trained policy on a fixed, paired episode set: one episode per parallel environment.

    python scripts/evaluate.py --task ME5418-Go2-Flat-P2-H1 --checkpoint <run>/model_2499.pt --out <dir> --headless

Same protocol for every policy (fixed seed): healthy episodes plus, for each of the 12 actuators,
`--episodes-per-joint` episodes, each repeated at every alpha in `--alphas` (paired across alphas
and across policies). Each episode has its own command and fault onset. Random pushes are off.

Per episode (episodes.csv):
* primary   post_track: velocity tracking exp(-|v_xy - v_cmd|^2 / 0.05) (base-task reward kernel) averaged over the whole
            window from onset to the end, 0 after a fall (the pilot used 0.25, which scores standing still at 0.78)
* secondary early_track (same score over the first 1 s after onset) and fell_within_1s; survived, fall time, mean speed error, achieved / commanded speed, turn-rate drift
            |yaw rate - commanded yaw rate| (healthy window and after the fault)
* gait, before the fault (healthy window) and from 1 s after it (fault window, the faulty leg's
  foot excluded): touchdown rate, foot lift, foot slip while in contact, action saturation.
  These would have exposed the pilot's sliding, chattering gait that tracking scores did not.
`--dump-frames` also saves the clean 45-D frames and effectiveness per step (frames.npz) for the
offline fault-decoding test.

Corridor-task (`--protocol corridor` or `stress`): 15 s episodes on the straight
corridor at 0.25 m/s, loads L0-L4 (or 8 kg centred for `stress`, dead motors only), see
main_corridor(). `--jit-policy <policy.pt>` evaluates an exported TorchScript policy instead of a
checkpoint (flat walking policies on the corridor task: their critic has a different input size).

Exploratory run E1 (`--protocol rough`): the same corridor episodes
on the base task's rough-blind terrain (swapped in for flat-trained tasks), each pinned to a terrain group
(bumps, slope up/down, stairs up/down) and level (2, 4), loads 0 and 6 kg, dead motors only. The
usable-posture tilt is then measured against the ground plane under the trunk, and foot lift (from
world heights) is left out.

Goal-task (`--protocol goal`): at the onset a goal appears 10 m away, see
main_goal(). One row per episode: arrival, falls while walking, the scripted stop, and the wear and load-risk summaries of
metrics.GoalRecorder. `--goal-loads`, `--goal-alphas`, `--goal-per-cell`, `--bearings` set the test set
(stress: `--goal-loads 10 12 --goal-alphas 0`), `--no-lie-down` only stops the robot at the goal,
`--slowdown` adds the risk-based speed cap.
"""
import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Paired-episode evaluation with gait metrics.")
parser.add_argument("--task", required=True)
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--out", required=True, help="output folder (episodes.csv, summary.txt, policy.pt, frames.npz)")
parser.add_argument("--episodes-per-joint", type=int, default=8)
parser.add_argument("--healthy", type=int, default=24)
parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.3, 0.6])
parser.add_argument("--seconds", type=float, default=20.0)
parser.add_argument("--episode-seed", type=int, default=2024, help="fixes commands, onsets and faults")
parser.add_argument("--dump-frames", action="store_true")
parser.add_argument("--seed", type=int, default=42, help="simulation / randomization seed (keep fixed across policies)")
parser.add_argument("--protocol", choices=("partA", "corridor", "stress", "rough", "goal"), default="partA")
parser.add_argument("--jit-policy", default=None, help="exported policy.pt instead of --checkpoint (corridor protocols)")
parser.add_argument("--per-cell", type=int, default=16, help="corridor: episodes per load x actuator (x each alpha)")
parser.add_argument("--healthy-per-load", type=int, default=24)
parser.add_argument("--rough-per-cell", type=int, default=8, help="rough: dead-motor episodes per joint x terrain x level x load")
parser.add_argument("--rough-healthy-per-cell", type=int, default=24)
parser.add_argument("--terrain-seed", type=int, default=0, help="rough ground: terrain generator seed (training used 0)")
parser.add_argument("--rough-goal", action="store_true", help="goal: on rough ground, one episode per tile x load x bearing x motor at alpha 0")
parser.add_argument("--goal-loads", type=float, nargs="+", default=None, help="goal: centred loads, kg (default 0 5 8)")
parser.add_argument("--goal-alphas", type=float, nargs="+", default=None, help="goal: default 0 0.05 0.3 0.6")
parser.add_argument("--bearings", type=float, nargs="+", default=None, help="goal: degrees, left positive (default 0 +-45 +-90 180)")
parser.add_argument("--goal-per-cell", type=int, default=4, help="goal: episodes per load x bearing x actuator (x each alpha)")
parser.add_argument("--goal-healthy-per-cell", type=int, default=8, help="goal: healthy episodes per load x bearing")
parser.add_argument("--lie-down", action=argparse.BooleanOptionalAction, default=True, help="goal: scripted lie-down and abort rule")
parser.add_argument("--slowdown", action="store_true", help="goal: risk-based speed cap")
parser.add_argument("--lie-rear-first", action="store_true", help="goal: lie-down folds the rear legs first (evaluation-only variant, did not help)")
parser.add_argument("--controller", choices=("trot",), default=None,
                    help="goal: run the conventional baseline (source/me5418_fault/conventional.py) instead of a policy; no checkpoint needed")
parser.add_argument("--policy-name", default=None, help="label written to episodes.csv (default: checkpoint path)")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import csv  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_jit  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

import me5418_fault.tasks  # noqa: E402,F401
from me5418_fault.fault_model import JOINT_NAMES, LEGS  # noqa: E402

from me5418_fault.metrics import ONSET_RANGE_S, TRACK_SIGMA2, episode_specs, gait_metrics  # noqa: E402,F401
from me5418_fault.metrics import (  # noqa: E402
    CORRIDOR_SPEED, GOAL_ALPHAS, GOAL_BEARINGS_DEG, GOAL_LOADS_KG, GOAL_TIME_LIMIT_S, LIE_TOTAL_S, STRESS_LOAD,
    TEST_LOADS, GoalRecorder, corridor_episode_specs, corridor_progress, goal_episode_specs, mission_success,
    goal_summary_text, rough_episode_specs, rough_goal_episode_specs, sign_reversals,
)
from me5418_fault.conventional import TrotController  # noqa: E402
from me5418_fault.payload import apply_payload  # noqa: E402
from me5418_fault.env_cfg import CorridorGo2EnvCfg, rough_terrain_cfg  # noqa: E402
from me5418_fault.route import LIE_REASONS, tilt_from_projected_gravity  # noqa: E402
from me5418_fault.terrain import ROUGH_TEST_GROUPS, ROUGH_TEST_LEVELS, first_column, ground_tilt  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402


def load_policy(env, agent_cfg, checkpoint, device):
    """Runner of the task's own kind (PPO or distillation), checkpoint loaded; returns (act, network).
    For a distilled student, act is the student alone (the teacher is not used)."""
    runner_cls = DistillationRunner if agent_cfg.class_name == "DistillationRunner" else OnPolicyRunner
    runner = runner_cls(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(checkpoint)
    return runner.get_inference_policy(device=device), runner.alg.policy


def reset_memory(policy_nn, dones):
    """Recurrent policies: zero the hidden state of every robot whose episode ended in this step (Isaac Lab
    respawns it inside that step), as the training loop does."""
    if policy_nn is not None and getattr(policy_nn, "is_recurrent", False):
        policy_nn.reset(dones)


def export_jit(policy_nn, out):
    """TorchScript policy incl. observation normalizer (as in the base task play.py); feed-forward PPO actors only."""
    if getattr(policy_nn, "is_recurrent", False):
        return
    export_policy_as_jit(policy_nn, normalizer=getattr(policy_nn, "actor_obs_normalizer", None),
                         path=str(out), filename="policy.pt")


def main():
    specs = episode_specs(args_cli.episodes_per_joint, args_cli.healthy, args_cli.alphas, args_cli.episode_seed)
    n = len(specs)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=n)
    env_cfg.seed = args_cli.seed
    env_cfg.episode_length_s = args_cli.seconds
    env_cfg.events.push_robot = None                      # no random pushes during evaluation
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    env = gym.make(args_cli.task, cfg=env_cfg)
    base = env.unwrapped
    base.set_evaluation_episodes(joint=[s["joint"] for s in specs], alpha=[s["alpha"] for s in specs],
                                 onset=[s["onset"] for s in specs], commands=[s["command"] for s in specs])
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)   # resets: episodes start here
    policy, policy_nn = load_policy(env, agent_cfg, args_cli.checkpoint, base.device)
    out = Path(args_cli.out); out.mkdir(parents=True, exist_ok=True)
    export_jit(policy_nn, out)

    dt = base.step_dt
    T = int(base.max_episode_length) - 1
    feet_sensor, feet_body = base._feet_contact_sensor_ids, base._feet_ids_robot
    cmd = torch.tensor([s["command"] for s in specs], device=base.device)
    rec = {k: [] for k in ("alive", "track", "err", "yaw_err", "vx", "contact", "foot_z", "foot_v", "sat", "frame", "eff")}
    obs = env.get_observations()
    with torch.inference_mode():
        alive = torch.ones(n, dtype=torch.bool, device=base.device)
        fall_step = torch.full((n,), -1, dtype=torch.long, device=base.device)
        for t in range(T):
            frame, eff = base.clean_frame.clone(), base.effectiveness.clone()   # what the policy acts on now
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            reset_memory(policy_nn, dones)
            data = base._robot.data
            v = data.root_lin_vel_b[:, :2]
            err2 = ((v - cmd[:, :2]) ** 2).sum(-1)
            # Isaac Lab resets an environment inside the step that ends its episode (fall or time-out),
            # so the state read after that step is the respawned robot: only steps that did not end
            # the episode count.
            ended = dones.bool()
            rec["alive"].append(alive & ~ended)
            rec["track"].append(torch.exp(-err2 / TRACK_SIGMA2)); rec["err"].append(err2.sqrt()); rec["vx"].append(v[:, 0])
            rec["yaw_err"].append((data.root_ang_vel_b[:, 2] - cmd[:, 2]).abs())      # turn-rate drift
            rec["contact"].append(base._contact_sensor.data.net_forces_w[:, feet_sensor].norm(dim=-1) > 1.0)
            rec["foot_z"].append(data.body_pos_w[:, feet_body, 2])
            rec["foot_v"].append(data.body_lin_vel_w[:, feet_body, :2].norm(dim=-1))
            rec["sat"].append((actions.abs() >= 0.99 * base.cfg.desired_clip_actions).any(-1))
            if args_cli.dump_frames:
                rec["frame"].append(frame); rec["eff"].append(eff)
            fell = ended & base.reset_terminated & alive
            fall_step[fell] = t
            alive &= ~ended
    R = {k: torch.stack(v).cpu().numpy() for k, v in rec.items() if v}
    alive_t = R["alive"]                                   # step t's data belongs to the evaluated episode
    # healthy episodes also have an "onset": it only splits their healthy and post windows
    onset_step = np.array([int(np.ceil(s["onset"] / dt)) for s in specs])
    tt = np.arange(T)[:, None]
    post = tt >= onset_step[None]
    fault_leg = np.array([JOINT_NAMES[s["joint"]].split("_")[0] if s["joint"] >= 0 else "" for s in specs])
    feet_all = np.ones((n, 4), dtype=bool)
    feet_fault = np.array([[leg != fl for leg in LEGS] for fl in fault_leg])
    healthy_win = (tt >= int(1.0 / dt)) & ~post & alive_t
    fault_win = (tt >= onset_step[None] + int(1.0 / dt)) & alive_t
    g_h = gait_metrics(R["contact"], R["foot_z"], R["foot_v"], R["sat"], healthy_win, dt, feet_all)
    g_f = gait_metrics(R["contact"], R["foot_z"], R["foot_v"], R["sat"], fault_win, dt, feet_fault)
    post_steps = np.maximum(T - onset_step, 1)
    # early recovery (secondary outcome): tracking over the first 1 s after onset, 0 after a fall.
    # Data at step t is the state after physics step t, which already runs with the fault iff t >= onset_step.
    early_n = int(round(1.0 / dt))
    early = post & (tt < onset_step[None] + early_n)
    rows = []
    for i, s in enumerate(specs):
        pw = post[:, i] & alive_t[:, i]
        cmd_speed = float(np.linalg.norm(s["command"][:2]))
        row = {"task": args_cli.task, "checkpoint": args_cli.checkpoint, "episode": s["episode"],
               "joint": JOINT_NAMES[s["joint"]] if s["joint"] >= 0 else "none", "alpha": s["alpha"],
               "onset_s": s["onset"], "cmd_vx": s["command"][0], "cmd_vy": s["command"][1], "cmd_yaw": s["command"][2],
               "survived": int(fall_step[i] < 0), "fall_after_onset_s": float((fall_step[i] - onset_step[i]) * dt) if fall_step[i] >= 0 else "",
               "post_track": float((R["track"][:, i] * pw).sum() / post_steps[i]),
               "early_track": float((R["track"][:, i] * (early[:, i] & alive_t[:, i])).sum() / early_n),
               "fell_within_1s": int(0 <= fall_step[i] - onset_step[i] < early_n),
               "post_speed_err": float(R["err"][pw, i].mean()) if pw.any() else "",
               "post_yaw_err": float(R["yaw_err"][pw, i].mean()) if pw.any() else "",
               "healthy_yaw_err": float(R["yaw_err"][healthy_win[:, i], i].mean()) if healthy_win[:, i].any() else "",
               "post_speed_ratio": float(R["vx"][pw, i].mean() / s["command"][0]) if pw.any() and s["command"][0] > 0 else ""}
        for prefix, g in (("healthy_", g_h), ("fault_", g_f)):
            row.update({prefix + k: (float(v[i]) if np.isfinite(v[i]) else "") for k, v in g.items()})
        rows.append(row)
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "episodes.json").write_text(json.dumps(specs))
    if args_cli.dump_frames:
        np.savez_compressed(out / "frames.npz", frame=R["frame"].astype(np.float32), eff=R["eff"].astype(np.float32),
                            alive=alive_t, onset_step=onset_step, joint=np.array([s["joint"] for s in specs]))
    summary(rows, out)
    env.close()


CORRIDOR_SECONDS = 15.0
BRIEF_CONTACT_S = 0.5


def longest_run(x):
    """(T, N) bool -> (N,) length of the longest run of True."""
    best = np.zeros(x.shape[1], int); cur = np.zeros(x.shape[1], int)
    for row in x:
        cur = np.where(row, cur + 1, 0); best = np.maximum(best, cur)
    return best


def print_terrain_check(base):
    """Generator seed and a checksum of the tile origins, as tests/isaac_terrain_check.py."""
    t = base._terrain
    print(f"terrain seed {t.cfg.terrain_generator.seed}: tile origin checksum {t.terrain_origins.sum().item():.6f} "
          f"(abs {t.terrain_origins.abs().sum().item():.6f})")


def main_corridor():
    """Corridor evaluation: one 15 s corridor episode per environment."""
    rough = args_cli.protocol == "rough"
    if args_cli.protocol == "stress":
        specs = corridor_episode_specs(args_cli.per_cell, 0, [0.0], args_cli.episode_seed, loads={"S8": STRESS_LOAD})
    elif rough:
        specs = rough_episode_specs(args_cli.rough_per_cell, args_cli.rough_healthy_per_cell, args_cli.episode_seed,
                                    list(ROUGH_TEST_GROUPS), ROUGH_TEST_LEVELS)
    else:
        specs = corridor_episode_specs(args_cli.per_cell, args_cli.healthy_per_load, args_cli.alphas,
                                       args_cli.episode_seed)
    n = len(specs)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=n)
    env_cfg.seed = args_cli.seed
    env_cfg.episode_length_s = CORRIDOR_SECONDS + 0.1        # the recorded window ends before the time-out
    env_cfg.events.push_robot = None
    if rough and env_cfg.terrain.terrain_generator is None:
        env_cfg.terrain = rough_terrain_cfg()                 # flat-trained policy on the rough test set
    elif not rough and env_cfg.terrain.terrain_generator is not None:
        env_cfg.terrain = CorridorGo2EnvCfg().terrain         # rough-trained policy (E1) on the flat test sets
    if rough:
        env_cfg.terrain.terrain_generator.seed = args_cli.terrain_seed
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env = gym.make(args_cli.task, cfg=env_cfg)
    base = env.unwrapped
    if rough:
        cols = [first_column(base.terrain_columns, ROUGH_TEST_GROUPS[s["terrain"]]) for s in specs]
        base.set_terrain_evaluation(cols, [s["level"] for s in specs])
        print_terrain_check(base)
    apply_payload(base, None, [s["payload"] for s in specs], env_cfg.events.trunk_payload.params["dist"])
    base.set_corridor_evaluation(joint=[s["joint"] for s in specs], alpha=[s["alpha"] for s in specs],
                                 onset=[s["onset"] for s in specs], speed=CORRIDOR_SPEED)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    out = Path(args_cli.out); out.mkdir(parents=True, exist_ok=True)
    policy_nn = None
    if args_cli.jit_policy:
        jit = torch.jit.load(args_cli.jit_policy, map_location=base.device).eval()
        policy = lambda o: jit(o["policy"])
        label = args_cli.policy_name or args_cli.jit_policy
    else:
        policy, policy_nn = load_policy(env, agent_cfg, args_cli.checkpoint, base.device)
        export_jit(policy_nn, out)
        label = args_cli.policy_name or args_cli.checkpoint

    dt = base.step_dt
    T = int(round(CORRIDOR_SECONDS / dt))
    ids = base._ids_joints_order
    feet_sensor, feet_body = base._feet_contact_sensor_ids, base._feet_ids_robot
    keys = ("s", "e", "psi", "h", "tilt", "track", "yaw_err", "yaw_rate", "acc", "power", "wobble", "thigh", "calf", "fall",
            "contact", "foot_z", "foot_v", "sat")
    rec = {k: [] for k in keys}
    fault_leg_idx = torch.tensor([LEGS.index(JOINT_NAMES[s["joint"]].split("_")[0]) if s["joint"] >= 0 else 0
                                  for s in specs], device=base.device)
    rows_n = torch.arange(n, device=base.device)
    obs = env.get_observations()
    with torch.inference_mode():
        for t in range(T):
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            reset_memory(policy_nn, dones)
            d = base._robot.data
            cmd = base._commands
            rec["fall"].append(dones.bool() & base.reset_terminated)
            rec["s"].append(base.corridor_s); rec["e"].append(base.corridor_e); rec["psi"].append(base.corridor_psi)
            if rough:
                up_w = math_utils.quat_apply(d.root_link_quat_w, torch.tensor([0.0, 0.0, 1.0], device=base.device).expand(n, 3))
                tilt = ground_tilt(up_w, base._height_scanner.data.ray_hits_w.nan_to_num(0.0))
            else:
                tilt = tilt_from_projected_gravity(d.projected_gravity_b)
            rec["h"].append(base.trunk_height); rec["tilt"].append(tilt)
            err2 = ((d.root_lin_vel_b[:, :2] - cmd[:, :2]) ** 2).sum(-1)
            rec["track"].append(torch.exp(-err2 / TRACK_SIGMA2))
            rec["yaw_err"].append((d.root_ang_vel_b[:, 2] - cmd[:, 2]).abs())
            rec["yaw_rate"].append(d.root_ang_vel_b[:, 2])
            rec["acc"].append(base.load_acc)
            rec["power"].append((d.applied_torque[:, ids] * d.joint_vel[:, ids]).abs().sum(-1))
            rec["wobble"].append(d.root_ang_vel_b[:, :2].norm(dim=-1))
            rec["thigh"].append(base.thigh_contact[rows_n, fault_leg_idx])
            rec["calf"].append(base.calf_contact[rows_n, fault_leg_idx])
            rec["contact"].append(base._contact_sensor.data.net_forces_w[:, feet_sensor].norm(dim=-1) > 1.0)
            rec["foot_z"].append(d.body_pos_w[:, feet_body, 2])
            rec["foot_v"].append(d.body_lin_vel_w[:, feet_body, :2].norm(dim=-1))
            rec["sat"].append((actions.abs() >= 0.99 * base.cfg.desired_clip_actions).any(-1))
            if dones.any() and not (dones.bool() & base.reset_terminated).equal(dones.bool()):
                raise RuntimeError("time-out inside the recorded window")
    R = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}
    alive = ~np.cumsum(R["fall"], 0).astype(bool)          # False from the fall step on
    onset_step = np.array([int(np.ceil(s["onset"] / dt)) for s in specs])
    Q = corridor_progress(R["s"], R["e"], R["h"], R["tilt"], alive, onset_step, dt, CORRIDOR_SPEED)
    Q1 = corridor_progress(R["s"], R["e"], R["h"], R["tilt"], alive, onset_step, dt, CORRIDOR_SPEED,
                           end_step=onset_step + int(round(1.0 / dt)))
    success = mission_success(Q["q"], Q["fell"], Q["exited"])
    tt = np.arange(T)[:, None]
    post = (tt >= onset_step[None]) & alive
    pre = (tt < onset_step[None]) & (tt >= int(1.0 / dt)) & alive
    fall_step = np.where(Q["fell"], R["fall"].argmax(0), -1)
    early_n = int(round(1.0 / dt))
    early = (tt >= onset_step[None]) & (tt < onset_step[None] + early_n)
    feet_all = np.ones((n, 4), bool)
    feet_fault = np.array([[leg != (JOINT_NAMES[s["joint"]].split("_")[0] if s["joint"] >= 0 else "") for leg in LEGS]
                           for s in specs])
    fault_win = (tt >= onset_step[None] + early_n) & alive
    g_h = gait_metrics(R["contact"], R["foot_z"], R["foot_v"], R["sat"], pre, dt, feet_all)
    g_f = gait_metrics(R["contact"], R["foot_z"], R["foot_v"], R["sat"], fault_win, dt, feet_fault)
    thigh_post = R["thigh"] & post
    rev_pre, rev_post = sign_reversals(R["yaw_rate"], pre), sign_reversals(R["yaw_rate"], post)
    secs = lambda m: np.maximum(m.sum(0), 1) * dt
    thigh_bout = longest_run(thigh_post) * dt
    mean_over = lambda x, m, i: float(x[m[:, i], i].mean()) if m[:, i].any() else ""
    rows = []
    for i, sp in enumerate(specs):
        pw = post[:, i]
        dist_m = float(R["s"][pw, i][-1] - R["s"][max(onset_step[i] - 1, 0), i]) if pw.any() else 0.0
        energy = float(R["power"][pw, i].sum() * dt)
        has_fault = sp["joint"] >= 0
        row = {"task": args_cli.task, "policy": label, "episode": sp["episode"],
               **({"terrain": sp["terrain"], "level": sp["level"]} if rough else {}), "load": sp["load"],
               "load_kg": sp["payload"][0], "joint": JOINT_NAMES[sp["joint"]] if has_fault else "none",
               "jtype": JOINT_NAMES[sp["joint"]].split("_")[1] if has_fault else "none",
               "alpha": sp["alpha"], "onset_s": sp["onset"],
               "q": float(Q["q"][i]), "q_1s": float(Q1["q"][i]), "mission": int(success[i]),
               "survived": int(not Q["fell"][i]), "exited": int(Q["exited"][i]),
               "pre_fault_fail": int(Q["pre_fault_fail"][i]),
               "fall_after_onset_s": float((fall_step[i] - onset_step[i]) * dt) if fall_step[i] >= 0 else "",
               "fell_within_1s": int(0 <= fall_step[i] - onset_step[i] < early_n),
               "crawl_s": float(Q["crawl_s"][i]),
               "post_track": float((R["track"][:, i] * pw).sum() / max(T - onset_step[i], 1)),   # flat walking score
               "early_track": float((R["track"][:, i] * (early[:, i] & alive[:, i])).sum() / early_n),
               "post_abs_e": mean_over(np.abs(R["e"]), post, i), "post_max_abs_e": float(np.abs(R["e"][pw, i]).max()) if pw.any() else "",
               "post_abs_psi_deg": mean_over(np.degrees(np.abs(R["psi"])), post, i),
               "healthy_abs_psi_deg": mean_over(np.degrees(np.abs(R["psi"])), pre, i),
               "post_yaw_err": mean_over(R["yaw_err"], post, i),
               "healthy_yaw_reversals_hz": float(rev_pre[i] / secs(pre)[i]),
               "post_yaw_reversals_hz": float(rev_post[i] / secs(post)[i]),
               "post_tilt_deg": mean_over(np.degrees(R["tilt"]), post, i),
               "post_wobble": mean_over(R["wobble"], post, i),
               "post_height": mean_over(R["h"], post, i),
               "post_load_acc2": mean_over(R["acc"], post, i), "healthy_load_acc2": mean_over(R["acc"], pre, i),
               "energy_per_m": energy / dist_m if dist_m > 0.05 else "",
               "progress_m": dist_m,
               "thigh_contact_frac": float(thigh_post[:, i].sum() / max(pw.sum(), 1)) if has_fault else "",
               "thigh_contact_any": int(thigh_post[:, i].any()) if has_fault else "",
               "thigh_contact_longest_s": float(thigh_bout[i]) if has_fault else "",
               "thigh_contact_sustained": int(thigh_bout[i] >= BRIEF_CONTACT_S) if has_fault else "",
               # diagnostic: the faulty leg's calf link (not the foot) on the ground
               "calf_contact_frac": float((R["calf"][:, i] & pw).sum() / max(pw.sum(), 1)) if has_fault else ""}
        for prefix, g in (("healthy_", g_h), ("fault_", g_f)):
            row.update({prefix + k: (float(v[i]) if np.isfinite(v[i]) and not (rough and "lift" in k) else "")
                        for k, v in g.items()})
        rows.append(row)
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "episodes.json").write_text(json.dumps(specs))
    corridor_summary(rows, out)
    env.close()


def main_goal():
    """Goal evaluation: one goal episode per environment, summarized while
    it runs. The recording stops when every episode has fallen or finished its stop phase."""
    rough = args_cli.rough_goal
    loads = args_cli.goal_loads if args_cli.goal_loads is not None else GOAL_LOADS_KG
    bearings = args_cli.bearings if args_cli.bearings is not None else GOAL_BEARINGS_DEG
    if rough:
        specs = rough_goal_episode_specs(1, 1, args_cli.episode_seed, list(ROUGH_TEST_GROUPS), ROUGH_TEST_LEVELS, loads, bearings,
                                         args_cli.goal_alphas if args_cli.goal_alphas is not None else (0.0,))
    else:
        specs = goal_episode_specs(args_cli.goal_per_cell, args_cli.goal_healthy_per_cell,
                                   args_cli.goal_alphas if args_cli.goal_alphas is not None else GOAL_ALPHAS,
                                   args_cli.episode_seed, loads, bearings)
    n = len(specs)
    seconds = ONSET_RANGE_S[1] + GOAL_TIME_LIMIT_S + LIE_TOTAL_S + 0.5   # the abort decision can lag by a step
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=n)
    env_cfg.seed = args_cli.seed
    env_cfg.episode_length_s = seconds + 0.1
    env_cfg.events.push_robot = None
    if rough:
        if env_cfg.terrain.terrain_generator is None:
            env_cfg.terrain = rough_terrain_cfg()
        env_cfg.terrain.terrain_generator.seed = args_cli.terrain_seed
    elif env_cfg.terrain.terrain_generator is not None:
        env_cfg.terrain = CorridorGo2EnvCfg().terrain
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env = gym.make(args_cli.task, cfg=env_cfg)
    base = env.unwrapped
    if rough:
        cols = [first_column(base.terrain_columns, ROUGH_TEST_GROUPS[s["terrain"]]) for s in specs]
        base.set_terrain_evaluation(cols, [s["level"] for s in specs])
        print_terrain_check(base)
    apply_payload(base, None, [s["payload"] for s in specs], env_cfg.events.trunk_payload.params["dist"])
    base.set_goal_evaluation(joint=[s["joint"] for s in specs], alpha=[s["alpha"] for s in specs],
                             onset=[s["onset"] for s in specs],
                             bearing=[np.radians(s["bearing_deg"]) for s in specs],
                             speed=CORRIDOR_SPEED, lie_down=args_cli.lie_down, slowdown=args_cli.slowdown,
                             lie_rear_first=args_cli.lie_rear_first)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    out = Path(args_cli.out); out.mkdir(parents=True, exist_ok=True)
    controller, policy_nn = None, None
    if args_cli.controller:
        controller = TrotController(base.num_envs, base.device)
        policy = lambda o: controller.act(base)
        label = args_cli.policy_name or "Conventional trot"
    elif args_cli.jit_policy:
        jit = torch.jit.load(args_cli.jit_policy, map_location=base.device).eval()
        policy = lambda o: jit(o["policy"])
        label = args_cli.policy_name or args_cli.jit_policy
    else:
        policy, policy_nn = load_policy(env, agent_cfg, args_cli.checkpoint, base.device)
        label = args_cli.policy_name or args_cli.checkpoint

    dt = base.step_dt
    T = int(round(seconds / dt))
    limits = torch.zeros(12)
    for i, name in enumerate(JOINT_NAMES):
        jtype = name.split("_")[1]
        limits[i] = float(base._robot.actuators[jtype].cfg.effort_limit)
    rec = GoalRecorder([s["onset"] for s in specs], [s["joint"] for s in specs], limits.numpy(), dt, args_cli.lie_down)
    obs = env.get_observations()
    steps = 0
    with torch.inference_mode():
        for t in range(T):
            obs, _, dones, _ = env.step(policy(obs))
            reset_memory(policy_nn, dones)
            if controller is not None and dones.any():
                controller.reset(torch.nonzero(dones).squeeze(-1))
            steps = t + 1
            if dones.any() and not (dones.bool() & base.reset_terminated).equal(dones.bool()):
                raise RuntimeError("time-out inside the recorded window")
            rec.update(steps * dt, **base.goal_signals(dones))
            if rec.all_done():
                break
    if not rec.all_done():
        raise RuntimeError(f"{int((~rec.done).sum())} episodes unfinished after {seconds} s")
    summary_cols = rec.episodes()
    rows = []
    for i, sp in enumerate(specs):
        has_fault = sp["joint"] >= 0
        row = {"task": args_cli.task, "policy": label, "episode": sp["episode"], "load": sp["load"], "load_kg": sp["payload"][0],
               "joint": JOINT_NAMES[sp["joint"]] if has_fault else "none",
               "leg": JOINT_NAMES[sp["joint"]].split("_")[0] if has_fault else "none",
               "jtype": JOINT_NAMES[sp["joint"]].split("_")[1] if has_fault else "none",
               "alpha": sp["alpha"], "onset_s": sp["onset"], "bearing_deg": sp["bearing_deg"],
               **({"terrain": sp["terrain"], "level": sp["level"]} if rough else {})}
        for k, v in summary_cols.items():
            x = v[i]
            if k == "stop_reason":
                x = LIE_REASONS[int(x)]
            row[k] = "" if isinstance(x, float) and not np.isfinite(x) else (x.item() if hasattr(x, "item") else x)
        rows.append(row)
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "episodes.json").write_text(json.dumps(specs))
    goal_summary(rows, out, label, steps * dt)
    env.close()


def goal_summary(rows, out, label, seconds):
    text = goal_summary_text(rows, label, seconds)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


def corridor_summary(rows, out):
    f = lambda xs: float(np.mean([x for x in xs if x != ""])) if any(x != "" for x in xs) else float("nan")
    col = lambda rs, k: [r[k] for r in rs]
    lines = [f"policy: {rows[0]['policy']}"]
    healthy = [r for r in rows if r["joint"] == "none"]
    for load in sorted({r["load"] for r in healthy}):
        rs = [r for r in healthy if r["load"] == load]
        lines.append(f"healthy {load}: Q {f(col(rs, 'q')):.3f}, mission {f(col(rs, 'mission')):.2f}, survival "
                     f"{f(col(rs, 'survived')):.2f}, |heading err| {f(col(rs, 'post_abs_psi_deg')):.1f} deg, "
                     f"|offset| {f(col(rs, 'post_abs_e')):.3f} m, height {f(col(rs, 'post_height')):.3f} m, "
                     f"tilt {f(col(rs, 'post_tilt_deg')):.1f} deg, |a|^2 {f(col(rs, 'post_load_acc2')):.1f}, "
                     f"yaw reversals {f(col(rs, 'post_yaw_reversals_hz')):.2f} /s")
    if healthy:
        moving = healthy
        lines.append("healthy gait: touchdown "
                     f"{f(col(moving, 'healthy_td_hz_min')):.2f}-{f(col(moving, 'healthy_td_hz_max')):.2f} Hz, "
                     f"min foot lift {f(col(moving, 'healthy_lift_cm_min')):.1f} cm, slip {f(col(moving, 'healthy_slip_mean')):.3f} m/s")
    faulty = [r for r in rows if r["joint"] != "none"]
    for a in sorted({r["alpha"] for r in faulty}):
        rs = [r for r in faulty if r["alpha"] == a]
        lines.append(f"alpha={a} ({len(rs)} ep): Q {f(col(rs, 'q')):.3f}, mission {f(col(rs, 'mission')):.2f}, "
                     f"survival {f(col(rs, 'survived')):.2f}, exits {f(col(rs, 'exited')):.2f}, "
                     f"falls <1 s {f(col(rs, 'fell_within_1s')):.3f}, Q 1 s {f(col(rs, 'q_1s')):.3f}, "
                     f"crawl {f(col(rs, 'crawl_s')):.2f} s, Part A track {f(col(rs, 'post_track')):.3f}, "
                     f"|heading| {f(col(rs, 'post_abs_psi_deg')):.1f} deg, thigh contact {f(col(rs, 'thigh_contact_frac')):.3f}, "
                     f"calf contact {f(col(rs, 'calf_contact_frac')):.3f}")
        for jt in ("hip", "thigh", "calf"):
            sub = [r for r in rs if r["jtype"] == jt]
            lines.append(f"    {jt:<5}: Q {f(col(sub, 'q')):.3f}, survival {f(col(sub, 'survived')):.2f}, "
                         f"crawl {f(col(sub, 'crawl_s')):.2f} s, thigh contact {f(col(sub, 'thigh_contact_frac')):.3f}, "
                         f"calf contact {f(col(sub, 'calf_contact_frac')):.3f}")
        for load in sorted({r["load"] for r in rs}):
            sub = [r for r in rs if r["load"] == load]
            lines.append(f"    {load}: Q {f(col(sub, 'q')):.3f}, survival {f(col(sub, 'survived')):.2f}")
    if "terrain" in rows[0]:
        lines.append("by terrain (rough protocol): healthy Q / dead-motor Q, survival, tilt to ground")
        for terrain in dict.fromkeys(r["terrain"] for r in rows):
            for level in sorted({r["level"] for r in rows}):
                cell = [r for r in rows if r["terrain"] == terrain and r["level"] == level]
                h = [r for r in cell if r["joint"] == "none"]; d = [r for r in cell if r["joint"] != "none"]
                lines.append(f"    {terrain:<11} level {level}: healthy Q {f(col(h, 'q')):.3f} (survival "
                             f"{f(col(h, 'survived')):.2f}) / dead Q {f(col(d, 'q')):.3f} (survival "
                             f"{f(col(d, 'survived')):.2f}, hip {f(col([r for r in d if r['jtype'] == 'hip'], 'q')):.3f}, "
                             f"thigh {f(col([r for r in d if r['jtype'] == 'thigh'], 'q')):.3f}, "
                             f"calf {f(col([r for r in d if r['jtype'] == 'calf'], 'q')):.3f}), "
                             f"tilt {f(col(d, 'post_tilt_deg')):.1f} deg")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


def summary(rows, out):
    """Short text summary, including the gait acceptance check (PLAN_v2.md)."""
    f = lambda xs: float(np.mean([x for x in xs if x != ""])) if any(x != "" for x in xs) else float("nan")
    lines = []
    healthy = [r for r in rows if r["joint"] == "none"]
    moving = [r for r in healthy if np.hypot(r["cmd_vx"], r["cmd_vy"]) > 0.05]
    lines.append(f"healthy: survival {f([r['survived'] for r in healthy]):.2f}, post_track {f([r['post_track'] for r in healthy]):.3f}")
    lines.append("healthy gait (moving commands): "
                 f"touchdown {f([r['healthy_td_hz_min'] for r in moving]):.2f}-{f([r['healthy_td_hz_max'] for r in moving]):.2f} Hz, "
                 f"min foot lift {f([r['healthy_lift_cm_min'] for r in moving]):.1f} cm, slip {f([r['healthy_slip_mean'] for r in moving]):.3f} m/s, "
                 f"saturation {f([r['healthy_sat_frac'] for r in moving]):.3f}, turn-rate drift {f([r['healthy_yaw_err'] for r in moving]):.3f} rad/s")
    lines.append("  G2 thresholds (PREREG_phase2.md): touchdown 0.8-3 Hz on all feet, lift >= 3 cm, slip < 0.1 m/s, "
                 "saturation < 0.05, drift < 0.15 rad/s")
    for a in sorted({r["alpha"] for r in rows if r["joint"] != "none"}):
        rs = [r for r in rows if r["joint"] != "none" and r["alpha"] == a]
        lines.append(f"alpha={a}: survival {f([r['survived'] for r in rs]):.2f}, post_track {f([r['post_track'] for r in rs]):.3f}, "
                     f"early_track (1 s) {f([r['early_track'] for r in rs]):.3f}, falls within 1 s {f([r['fell_within_1s'] for r in rs]):.3f}, "
                     f"speed ratio {f([r['post_speed_ratio'] for r in rs]):.2f}, 3-leg lift {f([r['fault_lift_cm_min'] for r in rs]):.1f} cm, "
                     f"3-leg touchdown {f([r['fault_td_hz_min'] for r in rs]):.2f} Hz, drift {f([r['post_yaw_err'] for r in rs]):.3f} rad/s")
        for jt in ("hip", "thigh", "calf"):
            sub = [r for r in rs if r["joint"].endswith(f"{jt}_joint")]
            lines.append(f"    {jt:<5}: survival {f([r['survived'] for r in sub]):.2f}, post_track {f([r['post_track'] for r in sub]):.3f}, "
                         f"speed ratio {f([r['post_speed_ratio'] for r in sub]):.2f}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    {"partA": main, "goal": main_goal}.get(args_cli.protocol, main_corridor)()
    simulation_app.close()

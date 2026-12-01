"""Record one robot walking while an actuator fails mid-walk (the demo the base task's videos lack).

    python scripts/record_onset.py --task ME5418-Go2-Flat-P2-H1 --checkpoint <run>/model_2499.pt \
        --fault FR_thigh_joint --alpha 0 --onset 3 --vx 0.25 --out <dir> --headless

The robot starts healthy, walks on a fixed command, and the chosen actuator drops to `--alpha` at
`--onset` seconds; random pushes are off. The camera follows the robot (same framing as the
September reproduction's recorder). The file name records task, fault, alpha and onset. Next to
the video, <tag>.csv logs every frame (time, fault active, position and heading relative to the
start, body velocities, turn rate, height, foot contacts) for captions (scripts/caption_videos.py),
and <tag>.json the arguments and fall time.

Corridor tasks (ME5418-Go2-Corridor-*): `--payload MASS DX DY` sets the load, and the robot
follows its corridor (the start pose's line) through the route controller at `--vx`; the log then
also has the corridor offset and heading error (in the start frame, x and y are s and e).
`--terrain GROUP LEVEL` (run E1) places the robot on a rough-ground tile (bumps, slope_up, slope_down,
stairs_up, stairs_down; level 0-9), and the logged height is then the trunk height above the ground.
`--show-corridor` draws the corridor edges (+-0.4 m) as dots on the ground (visual only, no physics).

Goal clips (`--goal-bearing DEG`, corridor tasks; `--no-lie-down`, `--slowdown` as in evaluate.py): a
goal appears at the onset and is drawn as a red ball with its 0.30 m arrival circle. The robot runs until it
falls or its stop phase ends. Frames go straight to the file (an 89 s clip would not fit in memory), every
`--frame-skip` steps while travelling (a time-lapse) and every step from the stop on. The log and the
.json then also hold the goal, the stop reason and the outcome.
"""
import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Mid-walk fault onset video.")
parser.add_argument("--task", required=True)
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--fault", default="FR_thigh_joint", help="joint name from the shared order, or 'none'")
parser.add_argument("--alpha", type=float, default=0.0)
parser.add_argument("--onset", type=float, default=3.0)
parser.add_argument("--vx", type=float, default=0.25)
parser.add_argument("--vy", type=float, default=0.0)
parser.add_argument("--yaw", type=float, default=0.0)
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--payload", type=float, nargs=3, default=None, metavar=("MASS", "DX", "DY"),
                    help="corridor tasks: load in kg and its offset (m, x forward, y left)")
parser.add_argument("--terrain", nargs=2, default=None, metavar=("GROUP", "LEVEL"),
                    help="corridor tasks: rough-ground tile (run E1), e.g. stairs_down 4")
parser.add_argument("--terrain-seed", type=int, default=0, help="rough ground: terrain generator seed (training used 0)")
parser.add_argument("--show-corridor", action="store_true", help="corridor tasks: draw the corridor edges")
parser.add_argument("--goal-bearing", type=float, default=None, help="corridor tasks: goal clip, degrees, left positive")
parser.add_argument("--controller", choices=("trot",), default=None, help="goal clips: record the conventional baseline instead of a policy")
parser.add_argument("--lie-down", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--slowdown", action="store_true")
parser.add_argument("--frame-skip", type=int, default=3, help="goal clips: control steps per frame while travelling")
parser.add_argument("--save-trace", default=None, metavar="NPZ",
                    help="goal clips: also save the policy's inputs and outputs of every control step (validate.py replays them)")
parser.add_argument("--out", required=True)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args_cli).app

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

import me5418_fault.tasks  # noqa: E402,F401
from me5418_fault.conventional import TrotController  # noqa: E402
from me5418_fault.fault_model import JOINT_NAMES  # noqa: E402
from me5418_fault.env_cfg import rough_terrain_cfg  # noqa: E402
from me5418_fault.metrics import GOAL_RADIUS, GOAL_TIME_LIMIT_S, LIE_TOTAL_S, GoalRecorder  # noqa: E402
from me5418_fault.route import LIE_REASONS  # noqa: E402
from me5418_fault.payload import apply_payload  # noqa: E402
from me5418_fault.route import CORRIDOR_HALF_WIDTH  # noqa: E402
from me5418_fault.terrain import ROUGH_TEST_GROUPS, first_column  # noqa: E402


def runner_class(agent_cfg):
    """PPO runner, or the distillation runner for a distilled student (its act is the student alone; one robot,
    and the clip stops at a fall, so the recurrent state never needs a reset)."""
    return DistillationRunner if agent_cfg.class_name == "DistillationRunner" else OnPolicyRunner


def draw_corridor(base, length=5.0, spacing=0.1):
    """Dots along both corridor edges of robot 0, dropped onto the ground by ray casting (visual only)."""
    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
    from isaaclab.sensors import RayCaster
    from isaaclab.utils.warp import raycast_mesh
    dev = base.device
    s = torch.arange(-0.5, length, spacing, device=dev)
    c, sn = torch.cos(base._corr_yaw[0]), torch.sin(base._corr_yaw[0])
    pts = []
    for e in (-CORRIDOR_HALF_WIDTH, CORRIDOR_HALF_WIDTH):
        x = base._corr_origin[0, 0] + s * c - e * sn
        y = base._corr_origin[0, 1] + s * sn + e * c
        pts.append(torch.stack((x, y, torch.full_like(x, 10.0)), -1))
    pts = torch.cat(pts)
    mesh = RayCaster.meshes[base._height_scanner.cfg.mesh_prim_paths[0]]
    down = torch.tensor([0.0, 0.0, -1.0], device=dev).expand_as(pts)
    hits = raycast_mesh(pts[None].contiguous(), down[None].contiguous(), mesh)[0][0]
    pts[:, 2] = torch.nan_to_num(hits[:, 2], nan=0.0) + 0.01
    markers = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/corridor", markers={
        "dot": sim_utils.SphereCfg(radius=0.015, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.4, 1.0)))}))
    markers.visualize(translations=pts)
    return markers


def draw_goal(base):
    """Red ball at robot 0's goal and dots on its arrival circle (visual only, no physics)."""
    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
    dev = base.device
    a = torch.linspace(0.0, 2 * math.pi, 41, device=dev)[:-1]
    g = base._goal_xy[0]
    ring = torch.stack((g[0] + GOAL_RADIUS * torch.cos(a), g[1] + GOAL_RADIUS * torch.sin(a), torch.full_like(a, 0.015)), -1)
    material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1))
    balls = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/goal", markers={
        "ball": sim_utils.SphereCfg(radius=0.06, visual_material=material),
        "dot": sim_utils.SphereCfg(radius=0.015, visual_material=material)}))
    pts = torch.cat((torch.tensor([[g[0], g[1], 0.06]], device=dev), ring))
    balls.visualize(translations=pts, marker_indices=torch.cat((torch.zeros(1), torch.ones(40))).long().to(dev))
    return balls


def main_goal_clip():
    """Clip of one goal episode (see the module docstring)."""
    import imageio.v2 as imageio
    import numpy as np
    joint = -1 if args_cli.fault == "none" else JOINT_NAMES.index(args_cli.fault)
    seconds = args_cli.onset + GOAL_TIME_LIMIT_S + LIE_TOTAL_S + 0.5
    cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    cfg.seed = args_cli.seed
    cfg.episode_length_s = seconds + 0.1
    cfg.events.push_robot = None
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.env_index = 0
    cfg.viewer.asset_name = "robot"
    cfg.viewer.body_name = None
    cfg.viewer.eye = (1.55, 1.25, 0.9)
    cfg.viewer.lookat = (0.0, 0.0, 0.25)
    if args_cli.terrain:
        if cfg.terrain.terrain_generator is None:
            cfg.terrain = rough_terrain_cfg()
        cfg.terrain.terrain_generator.seed = args_cli.terrain_seed
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    task_short = args_cli.task.removeprefix("ME5418-Go2-Corridor-")
    payload = args_cli.payload or [0.0, 0.0, 0.0]
    tag = (f"{task_short}_{args_cli.fault.removesuffix('_joint')}_a{args_cli.alpha:g}_onset{args_cli.onset:g}s_load{payload[0]:g}kg"
           f"_goal{args_cli.goal_bearing:+.0f}")
    if args_cli.terrain:
        tag += f"_{args_cli.terrain[0]}{args_cli.terrain[1]}_tiles{args_cli.terrain_seed}"
    out = Path(args_cli.out); out.mkdir(parents=True, exist_ok=True)
    env = gym.make(args_cli.task, cfg=cfg, render_mode="rgb_array")
    base = env.unwrapped
    if args_cli.terrain:
        group, level = args_cli.terrain
        base.set_terrain_evaluation([first_column(base.terrain_columns, ROUGH_TEST_GROUPS[group])], [int(level)])
    apply_payload(base, None, [payload], cfg.events.trunk_payload.params["dist"])
    base.set_goal_evaluation(joint=[joint], alpha=[args_cli.alpha], onset=[args_cli.onset],
                             bearing=[math.radians(args_cli.goal_bearing)], speed=args_cli.vx,
                             lie_down=args_cli.lie_down, slowdown=args_cli.slowdown)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    if args_cli.controller:                                       # the conventional baseline, no checkpoint
        controller = TrotController(base.num_envs, base.device)
        policy = lambda o: controller.act(base)
        tag = tag.replace(task_short, "Conventional", 1)
    else:
        runner = runner_class(agent_cfg)(wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=base.device)
    limits = [float(base._robot.actuators[n.split("_")[1]].cfg.effort_limit) for n in JOINT_NAMES]
    rec = GoalRecorder([args_cli.onset], [joint], limits, base.step_dt, args_cli.lie_down)
    d = base._robot.data
    start = d.root_pos_w[0, :2].clone()
    q = d.root_quat_w[0]
    yaw0 = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]).item(), 1 - 2 * (q[2] ** 2 + q[3] ** 2).item())
    c, s_ = math.cos(yaw0), math.sin(yaw0)
    to_start = lambda v: (c * v[0].item() + s_ * v[1].item(), -s_ * v[0].item() + c * v[1].item())
    rows, fell_at, marker = [], None, None
    writer = imageio.get_writer(str(out / f"{tag}-step-0.mp4"), fps=50, codec="libx264", quality=7, macro_block_size=8)

    def log(t):
        q = d.root_quat_w[0]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]).item(), 1 - 2 * (q[2] ** 2 + q[3] ** 2).item())
        x, y = to_start(d.root_pos_w[0, :2] - start)
        gx, gy = to_start(base._goal_xy[0] - start) if base.goal_on[0] else (float("nan"), float("nan"))
        contact = (base._contact_sensor.data.net_forces_w[0, base._feet_contact_sensor_ids].norm(dim=-1) > 1.0).tolist()
        rows.append({"t": round(t * base.step_dt, 3), "fault_active": int(joint >= 0 and float(base.effectiveness[0, joint]) < 1.0),
                     "x": x, "y": y, "heading_deg": math.degrees(math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0))),
                     "vx": d.root_lin_vel_b[0, 0].item(), "vy": d.root_lin_vel_b[0, 1].item(), "yaw_rate": d.root_ang_vel_b[0, 2].item(),
                     "height": d.root_pos_w[0, 2].item(), "contact": "".join("1" if v else "0" for v in contact),
                     "fell": int(fell_at is not None), "cmd_yaw": base._commands[0, 2].item(), "cmd_vx": base._commands[0, 0].item(),
                     "load_kg": payload[0], "goal_x": gx, "goal_y": gy, "goal_dist": base.goal_dist[0].item(),
                     "lie_reason": int(base.lie_reason[0])})

    obs = wrapped.get_observations()
    trace = {"obs": [], "action": [], "t": [], "fault_active": [], "goal_dist": [], "height": []}
    with torch.inference_mode():
        log(0)
        for t in range(int(seconds / base.step_dt)):
            action = policy(obs)
            if args_cli.save_trace:                               # input (45) and output (12) of the policy, robot 0
                trace["obs"].append(obs["policy"][0].cpu().numpy()); trace["action"].append(action[0].cpu().numpy())
                trace["t"].append(t * base.step_dt); trace["goal_dist"].append(base.goal_dist[0].item())
                trace["fault_active"].append(int(joint >= 0 and float(base.effectiveness[0, joint]) < 1.0))
                trace["height"].append(d.root_pos_w[0, 2].item())
            obs, _, dones, _ = wrapped.step(action)
            rec.update((t + 1) * base.step_dt, **base.goal_signals(dones))
            if dones[0] and base.reset_terminated[0]:
                fell_at = (t + 1) * base.step_dt
                break                                             # after a fall the env respawns
            if marker is None and base.goal_on[0]:
                marker = draw_goal(base)                          # noqa: F841 (kept alive)
            if base.lie_reason[0] > 0 or (t + 1) % args_cli.frame_skip == 0:
                writer.append_data(base.render())
                log(t + 1)
            if rec.all_done():
                for _ in range(25):                               # a last look at the end pose
                    obs, _, dones, _ = wrapped.step(policy(obs))
                    writer.append_data(base.render())
                    log(t + 1)
                break
    writer.close()
    ep = rec.episodes()
    if args_cli.save_trace:
        np.savez_compressed(args_cli.save_trace, **{k: np.asarray(v, dtype=np.float32) for k, v in trace.items()},
                            fault=args_cli.fault, alpha=args_cli.alpha, onset=args_cli.onset, load_kg=payload[0],
                            goal_bearing=args_cli.goal_bearing, step_dt=base.step_dt,
                            arrived=int(ep["arrived"][0]), fell=int(ep["fell"][0]))
    result = {k: (v[0].item() if hasattr(v[0], "item") else v[0]) for k, v in ep.items()}
    result["stop_reason"] = LIE_REASONS[int(result["stop_reason"])]
    env.close()
    with open(out / f"{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / f"{tag}.json").write_text(json.dumps({**vars(args_cli), "tag": tag, "fell_at": fell_at, "steps": len(rows) + 50, "result": result},
                                                default=lambda v: float(v) if isinstance(v, np.floating) else str(v)))
    print(f"{tag}: {'arrived' if result['arrived'] else 'did not arrive'}, {'fell (' + result['fall_phase'] + ')' if result['fell'] else 'no fall'}, stop {result['stop_reason']} after {result['stop_after_onset_s']:.1f} s, "
          f"final distance {result['final_dist_m']:.2f} m, final tilt {result['final_tilt_deg']:.1f} deg, video and log in {out}")


def main():
    joint = -1 if args_cli.fault == "none" else JOINT_NAMES.index(args_cli.fault)
    cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    cfg.seed = args_cli.seed
    cfg.episode_length_s = args_cli.seconds + 1.0
    cfg.events.push_robot = None
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.env_index = 0
    cfg.viewer.asset_name = "robot"
    cfg.viewer.body_name = None
    cfg.viewer.eye = (1.55, 1.25, 0.9)
    cfg.viewer.lookat = (0.0, 0.0, 0.32)
    if args_cli.terrain and cfg.terrain.terrain_generator is None:
        cfg.terrain = rough_terrain_cfg()
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    steps = int(args_cli.seconds / (cfg.sim.dt * cfg.decimation))
    corridor = args_cli.task.startswith("ME5418-Go2-Corridor-")
    task_short = args_cli.task.removeprefix("ME5418-Go2-Flat-").removeprefix("ME5418-Go2-Corridor-")
    tag = f"{task_short}_{args_cli.fault.removesuffix('_joint')}_a{args_cli.alpha:g}_onset{args_cli.onset:g}s"
    payload = args_cli.payload or [0.0, 0.0, 0.0]
    if corridor:
        tag += f"_load{payload[0]:g}kg" + (f"_{payload[1]:+g}_{payload[2]:+g}" if payload[1] or payload[2] else "")
        if args_cli.terrain:
            tag += f"_{args_cli.terrain[0]}{args_cli.terrain[1]}"
    out = Path(args_cli.out); out.mkdir(parents=True, exist_ok=True)

    env = gym.make(args_cli.task, cfg=cfg, render_mode="rgb_array")
    base = env.unwrapped
    if corridor:
        apply_payload(base, None, [payload], cfg.events.trunk_payload.params["dist"])
        base.set_corridor_evaluation(joint=[joint], alpha=[args_cli.alpha], onset=[args_cli.onset], speed=args_cli.vx)
        if args_cli.terrain:
            group, level = args_cli.terrain
            base.set_terrain_evaluation([first_column(base.terrain_columns, ROUGH_TEST_GROUPS[group])], [int(level)])
    else:
        base.set_evaluation_episodes(joint=[joint], alpha=[args_cli.alpha], onset=[args_cli.onset],
                                     commands=[[args_cli.vx, args_cli.vy, args_cli.yaw]])
    env = gym.wrappers.RecordVideo(env, video_folder=str(out), name_prefix=tag, step_trigger=lambda s: s == 0,
                                   video_length=steps, disable_logger=True)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = runner_class(agent_cfg)(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=base.device)
    obs = env.get_observations()
    markers = draw_corridor(base) if corridor and args_cli.show_corridor else None  # noqa: F841 (kept alive)
    # per-step log for captions and the path inset (one row per video frame; frame 0 = reset state)
    d = base._robot.data
    start = d.root_pos_w[0, :2].clone()
    yaw0 = None
    rows, fell_at = [], None

    def log(t):
        nonlocal yaw0
        q = d.root_quat_w[0]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]).item(), 1 - 2 * (q[2] ** 2 + q[3] ** 2).item())
        yaw0 = yaw if yaw0 is None else yaw0
        rel = d.root_pos_w[0, :2] - start
        # position in the start frame: x = initial heading direction, y = to its left
        c, s_ = math.cos(yaw0), math.sin(yaw0)
        contact = (base._contact_sensor.data.net_forces_w[0, base._feet_contact_sensor_ids].norm(dim=-1) > 1.0).tolist()
        rows.append({"t": round(t * base.step_dt, 3), "fault_active": int(joint >= 0 and float(base.effectiveness[0, joint]) < 1.0),
                     "x": c * rel[0].item() + s_ * rel[1].item(), "y": -s_ * rel[0].item() + c * rel[1].item(),
                     "heading_deg": math.degrees(math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0))),
                     "vx": d.root_lin_vel_b[0, 0].item(), "vy": d.root_lin_vel_b[0, 1].item(),
                     "yaw_rate": d.root_ang_vel_b[0, 2].item(),
                     "height": (d.root_pos_w[0, 2] - (base._height_scanner.data.ray_hits_w[0, :, 2].nan_to_num(0.0).mean()
                                                 if args_cli.terrain else 0.0)).item(),
                     "contact": "".join("1" if x else "0" for x in contact), "fell": int(fell_at is not None),
                     "cmd_yaw": base._commands[0, 2].item(), "load_kg": payload[0] if corridor else 0.0})

    with torch.inference_mode():
        log(0)
        for t in range(steps):
            obs, _, dones, _ = env.step(policy(obs))
            if dones[0] and base.reset_terminated[0] and fell_at is None:
                fell_at = (t + 1) * base.step_dt
            if fell_at is not None:
                break                                             # after a fall the env respawns: stop logging
            log(t + 1)
    env.close()
    with open(out / f"{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / f"{tag}.json").write_text(json.dumps({**vars(args_cli), "tag": tag, "fell_at": fell_at, "steps": steps}, default=str))
    mean = lambda x: sum(x) / len(x) if x else float("nan")
    before = [r["vx"] for r in rows if not r["fault_active"] and r["t"] >= 1.0]
    after = [r["vx"] for r in rows if r["fault_active"] and r["t"] >= args_cli.onset + 1.0]
    print(f"{tag}: {'FELL at %.1f s' % fell_at if fell_at else 'survived'}, forward speed {mean(before):.2f} m/s "
          f"before the fault, {mean(after):.2f} m/s from 1 s after it (command {args_cli.vx} m/s), "
          f"heading change {rows[-1]['heading_deg']:.0f} deg; video and log in {out}")


if __name__ == "__main__":
    main_goal_clip() if args_cli.goal_bearing is not None else main()
    app.close()

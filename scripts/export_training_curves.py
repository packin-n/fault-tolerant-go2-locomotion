"""Export training curves from the TensorBoard logs of Goal-task runs to one CSV (env isaaclab, CPU):

    python scripts/export_training_curves.py --logs ../isaac_work/runs/logs/rsl_rl/me5418_corridor \
        --runs L10=L10_s0 R1=R1_s0 R2=R2_s0 C1=C1_s0 --every 10 --out curves.csv
"""
import argparse
import csv
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAGS = {"mean_reward": "Train/mean_reward", "episode_length": "Train/mean_episode_length",
        "base_contact_log": "Episode_Termination/base_contact", "height_reward": "Episode_Reward/track_height_exp",
        "tracking_reward": "Episode_Reward/track_lin_vel_xy_exp", "value_loss": "Loss/value",
        "surrogate_loss": "Loss/surrogate", "entropy": "Loss/entropy", "learning_rate": "Loss/learning_rate",
        "action_std": "Policy/mean_noise_std", "curriculum_stage": "Curriculum/stage"}

parser = argparse.ArgumentParser()
parser.add_argument("--logs", required=True)
parser.add_argument("--runs", nargs="+", required=True, help="label=run name, e.g. L10=L10_s0")
parser.add_argument("--every", type=int, default=10)
parser.add_argument("--out", required=True)
args = parser.parse_args()

with open(args.out, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["run", "iteration", *TAGS])
    for item in args.runs:
        label, name = item.split("=")
        folder = sorted(Path(args.logs).glob(f"????-??-??_??-??-??_{name}"))[-1]
        events = EventAccumulator(str(folder), size_guidance={"scalars": 0})
        events.Reload()
        series = {k: {e.step: e.value for e in events.Scalars(tag)} for k, tag in TAGS.items()}
        steps = sorted(series["mean_reward"])
        for s in steps:
            if s % args.every == 0 or s == steps[-1]:
                writer.writerow([label, s, *(f"{series[k].get(s, float('nan')):.5g}" for k in TAGS)])
        print(label, folder.name, "iterations", len(steps), "last", steps[-1])

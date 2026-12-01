"""Validation of the supplied policies on a CPU, without a simulator.

    python validate.py                                   # both policies, each on its recorded episode
    python validate.py --policy Student-D1               # one of them (Rough-L10-C1 or Student-D1)
    python validate.py --policy Rough-L10-C1 --episode <other .npz> --every 2

Two trained policies are supplied, both reading the same 45 noisy onboard values (the fault is never an input):
- Rough-L10-C1 (models/Rough-L10-C1/model_9999.pt), the final PPO policy: a feed-forward actor
  45 -> 128 -> 128 -> 128 -> 12 with ELU activations, whose output is the mean of the Gaussian policy used at test time.
- Student-D1 (models/Student-D1/model_2999.pt), distilled from the privileged teacher T1: the inputs are normalized
  with the running mean and std stored in the checkpoint, pass a one-layer GRU with 256 units (its memory starts at
  zero when the episode starts), then an MLP 256 -> 128 -> 128 -> 128 -> 12 with ELU activations. The checkpoint
  also holds the frozen teacher's weights, which are not used here.

Each policy is rebuilt here in plain PyTorch. Its episode file was recorded in Isaac Lab (scripts/record_onset.py
--save-trace) on the goal task: the front-left calf motor dies 4 s into the walk (alpha 0, the policy is not told),
a 5 kg load sits on the trunk, and a goal appears 10 m ahead. For every control step (50 Hz) it holds the policy's 45
inputs and the 12 actions the policy produced in the simulator.

The script feeds the recorded inputs through the rebuilt network (for the student in order, step by step, so its
memory builds up as in the simulator) and checks that it gives the same actions, so the supplied weights are the
ones that walked that episode. It then prints the episode as it happened in the simulator
(distance to the goal, trunk height) and how the policy changed its commands to the failed leg after the fault.
Running the full simulation needs Isaac Lab and an NVIDIA GPU: see demo_gpu.sh and README.md.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = [f"{leg}_{j}" for j in ("hip", "thigh", "calf") for leg in LEGS]   # type-major, as in the environment
# the 45 policy inputs: base angular velocity (3), gravity in the body frame (3), velocity command (3),
# joint positions relative to the standing pose (12), joint velocities (12), last action (12)
SLICES = {"ang_vel": slice(0, 3), "gravity": slice(3, 6), "command": slice(6, 9), "joint_pos": slice(9, 21),
          "joint_vel": slice(21, 33), "last_action": slice(33, 45)}


POLICIES = {   # name: (checkpoint, recorded episode)
    "Rough-L10-C1": ("models/Rough-L10-C1/model_9999.pt", "data/episode_FL_calf_5kg.npz"),
    "Student-D1": ("models/Student-D1/model_2999.pt", "data/episode_FL_calf_5kg_student.npz"),
}


def mlp(n_in: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(),
                         nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 12))


def take(state: dict, prefix: str) -> dict:
    return {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}


def build_actor(state: dict) -> nn.Sequential:
    """The PPO actor from an rsl_rl checkpoint (keys actor.0, actor.2, actor.4, actor.6)."""
    actor = mlp(45)
    actor.load_state_dict(take(state, "actor."))
    return actor.eval()


class Student(nn.Module):
    """The distilled student: input normalization, GRU memory, MLP (rsl_rl StudentTeacherRecurrent.act_inference)."""

    def __init__(self, state: dict):
        super().__init__()
        self.register_buffer("mean", state["student_obs_normalizer._mean"])
        self.register_buffer("std", state["student_obs_normalizer._std"])
        self.gru = nn.GRU(45, 256)
        self.gru.load_state_dict(take(state, "memory_s.rnn."))
        self.mlp = mlp(256)
        self.mlp.load_state_dict(take(state, "student."))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs (T, 45), one episode from its start: the GRU runs over the steps in order, memory starting at zero."""
        x = (obs - self.mean) / (self.std + 1e-2)              # rsl_rl EmpiricalNormalization, eps 0.01
        h, _ = self.gru(x.unsqueeze(1))                        # (T, 1, 256)
        return self.mlp(h.squeeze(1))


def build_policy(checkpoint: Path) -> tuple[nn.Module, str]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    if "memory_s.rnn.weight_ih_l0" in state:
        return Student(state).eval(), "normalize -> GRU 256 -> 3 x 128 ELU -> 12"
    return build_actor(state), "45 -> 3 x 128 ELU -> 12"


def main():
    ap = argparse.ArgumentParser(description="Replay recorded episodes through the supplied policies (CPU).")
    ap.add_argument("--policy", choices=["all", *POLICIES], default="all")
    ap.add_argument("--episode", default=None, help="another recorded episode of the chosen policy (.npz)")
    ap.add_argument("--every", type=float, default=4.0, help="seconds between printed rows")
    args = ap.parse_args()
    names = list(POLICIES) if args.policy == "all" else [args.policy]
    if args.episode and len(names) > 1:
        ap.error("--episode needs --policy")
    ok = True
    for i, name in enumerate(names):
        if i:
            print("\n" + "=" * 100 + "\n")
        ckpt, episode = POLICIES[name]
        ok &= replay(name, HERE / ckpt, Path(args.episode) if args.episode else HERE / episode, args.every)
    raise SystemExit(0 if ok else 1)


def replay(name: str, checkpoint: Path, episode: Path, every: float) -> bool:
    actor, arch = build_policy(checkpoint)
    n_params = sum(p.numel() for p in actor.parameters())
    ep = np.load(episode)
    obs, recorded = torch.from_numpy(ep["obs"]), torch.from_numpy(ep["action"])
    with torch.no_grad():
        actions = actor(obs)                                          # (T, 12), all steps at once
    err = (actions - recorded).abs()
    fault, onset, dt = str(ep["fault"]), float(ep["onset"]), float(ep["step_dt"])
    t, active = ep["t"], ep["fault_active"].astype(bool)

    print(f"policy: {name}, {arch}, {n_params} parameters")
    print(f"episode: {episode.name}, {len(t)} control steps ({len(t) * dt:.1f} s), {fault} motor dead "
          f"(alpha {float(ep['alpha']):g}) from {onset:g} s, load {float(ep['load_kg']):g} kg, goal 10 m ahead")
    ok = err.max().item() < 1e-3
    print(f"\n1. Same actions as in the simulator: largest difference {err.max().item():.2e}, mean {err.mean().item():.2e} "
          f"-> {'PASS' if ok else 'FAIL'}")

    print("\n2. The episode as recorded in Isaac Lab")
    print(f"{'time s':>7} {'fault':>6} {'goal distance m':>16} {'trunk height m':>15} {'forward cmd m/s':>16}")
    step = max(1, int(round(every / dt)))
    for i in list(range(0, len(t), step)) + [len(t) - 1]:
        cmd = obs[i, SLICES["command"]][0].item()
        dist = ep["goal_dist"][i]
        dist_s = f"{dist:16.2f}" if t[i] >= onset and np.isfinite(dist) and dist < 50 else f"{'(no goal yet)':>16}"
        print(f"{t[i]:7.1f} {('dead' if active[i] else '-'):>6} {dist_s} {ep['height'][i]:15.3f} {cmd:16.2f}")
    arrived, fell = bool(ep["arrived"]), bool(ep["fell"])
    if arrived:   # walking ends at arrival; a fall after it happens in the scripted lie-down, which no policy is trained for
        print(f"result: reached the goal, {'fell in the scripted lie-down after arriving' if fell else 'no fall'}")
    else:
        print(f"result: did not reach the goal, {'fell' if fell else 'no fall'}")

    print("\n3. What the policy does with the failed leg (mean joint position relative to the standing pose, rad)")
    leg = fault.split("_")[0]
    idx = [JOINTS.index(f"{leg}_{j}") for j in ("hip", "thigh", "calf")]
    before = (t > 1.0) & ~active
    after = active & (t > onset + 1.0)
    pos = ep["obs"][:, SLICES["joint_pos"]]
    for name, k in zip(("hip", "thigh", "calf"), idx):
        print(f"   {leg}_{name:5s}: before the fault {pos[before, k].mean():+.3f}, from 1 s after it {pos[after, k].mean():+.3f}")
    print("   The policy is never told which motor failed; it infers it from the joint and body readings above.")
    return ok


if __name__ == "__main__":
    main()

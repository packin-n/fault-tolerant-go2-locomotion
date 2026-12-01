"""Fault schedule, observation history and sensor noise for the hidden-fault Go2 task.

Pure PyTorch, no Isaac Lab imports, so this logic is unit-tested on any machine
(`tests/test_fault_model.py`). The Isaac Lab environment (`env.py`) only calls into it.

Joint index convention (shared by actions, observations, alpha and fault labels): the base task's
`desired_joints_order`, i.e. joint type major, leg minor:
    0-3  FL/FR/RL/RR hip,   4-7  FL/FR/RL/RR thigh,   8-11  FL/FR/RL/RR calf
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

NUM_JOINTS = 12
JOINT_TYPES = ("hip", "thigh", "calf")
LEGS = ("FL", "FR", "RL", "RR")
JOINT_NAMES = [f"{leg}_{jtype}_joint" for jtype in JOINT_TYPES for leg in LEGS]

# One observation frame (the proposal's 45-D observation): body angular velocity (3), projected
# gravity (3), velocity command (3), joint position offsets (12), joint velocities (12), last action (12).
FRAME_DIM = 45
# Sensor-noise std per frame entry (legged_gym noise scales at noise_level 1; the command and the
# previous action are known exactly, so they get no noise).
FRAME_NOISE_STD = [0.2] * 3 + [0.05] * 3 + [0.0] * 3 + [0.01] * 12 + [1.5] * 12 + [0.0] * 12


def joint_index(leg: str, jtype: str) -> int:
    """Index of a joint in the shared order, e.g. joint_index("FL", "thigh") == 4."""
    # Block of the joint type (hip 0, thigh 1, calf 2) times 4 legs per block, plus the leg position.
    return JOINT_TYPES.index(jtype) * 4 + LEGS.index(leg)


@dataclass
class FaultDistribution:
    """Training distribution of single-actuator faults (one per episode at most).

    fault_prob    fraction of episodes that get a fault at all (0 for the nominal Policy 1)
    severe_prob   fraction of faulty episodes with a severe fault, alpha ~ U(0, severe_max);
                  the rest get alpha ~ U(severe_max, 1). Severe faults are over-sampled on purpose:
                  under alpha ~ U(0, 1) a dead actuator is a rare tail case.
    onset_range_s fault onset, seconds after the episode reset, ~ U(lo, hi)
    """
    fault_prob: float = 0.85
    severe_prob: float = 0.5
    severe_max: float = 0.2
    onset_range_s: tuple[float, float] = (0.0, 10.0)

    def __post_init__(self):
        # Reject nonsensical settings early: probabilities outside [0, 1] or severe_max outside (0, 1).
        if not (0.0 <= self.fault_prob <= 1.0 and 0.0 <= self.severe_prob <= 1.0 and 0.0 < self.severe_max < 1.0):
            raise ValueError(f"invalid fault distribution: {self}")
        lo, hi = self.onset_range_s
        if not 0.0 <= lo <= hi:
            raise ValueError("onset_range_s must satisfy 0 <= lo <= hi")


class FaultSchedule:
    """Per-environment fault state: which joint, how severe (alpha) and from when (onset).

    effectiveness(t) returns the (num_envs, 12) torque-effectiveness matrix at the times t since
    reset: 1 everywhere, except alpha at the faulty joint once t >= onset. An environment without
    a fault has alpha = 1 and onset = inf.
    """

    def __init__(self, num_envs: int, device: torch.device | str = "cpu"):
        self.num_envs, self.device = num_envs, torch.device(device)
        self.joint = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.alpha = torch.ones(num_envs, device=self.device)
        self.onset = torch.full((num_envs,), math.inf, device=self.device)

    @property
    def has_fault(self) -> torch.Tensor:
        """True for the environments that will have a fault in this episode."""
        return torch.isfinite(self.onset)

    def clear(self, env_ids: torch.Tensor):
        """Remove the fault of the given environments (healthy: alpha = 1, onset = inf)."""
        self.joint[env_ids] = 0
        self.alpha[env_ids] = 1.0
        self.onset[env_ids] = math.inf

    def sample(self, env_ids: torch.Tensor, dist: FaultDistribution, generator: torch.Generator | None = None,
               alpha_override: tuple[torch.Tensor, tuple[float, float]] | None = None):
        """Draw a new fault for every environment in env_ids.

        alpha_override = (mask (n,), (lo, hi)): for the masked episodes alpha ~ U(lo, hi) instead of the
        distribution's severe / mild mix (the curriculum's early stages; joint and onset unchanged)."""
        n = len(env_ids)
        if n == 0:
            return
        rand = lambda: torch.rand(n, device=self.device, generator=generator)
        has = rand() < dist.fault_prob
        joint = torch.randint(0, NUM_JOINTS, (n,), device=self.device, generator=generator)
        severe = rand() < dist.severe_prob
        u = rand()
        alpha = torch.where(severe, u * dist.severe_max, dist.severe_max + u * (1.0 - dist.severe_max))
        if alpha_override is not None:
            mask, (a_lo, a_hi) = alpha_override
            alpha = torch.where(mask, a_lo + u * (a_hi - a_lo), alpha)
        lo, hi = dist.onset_range_s
        onset = lo + rand() * (hi - lo)
        self.joint[env_ids] = torch.where(has, joint, torch.zeros_like(joint))
        self.alpha[env_ids] = torch.where(has, alpha, torch.ones_like(alpha))
        self.onset[env_ids] = torch.where(has, onset, torch.full_like(onset, math.inf))

    def set(self, env_ids: torch.Tensor, joint: torch.Tensor, alpha: torch.Tensor, onset: torch.Tensor):
        """Deterministic faults (evaluation). joint < 0 means no fault for that environment."""
        joint, alpha, onset = (torch.as_tensor(x, device=self.device) for x in (joint, alpha, onset))
        # joint < 0 marks a healthy episode; it is stored as alpha 1, onset inf.
        healthy = joint < 0
        self.joint[env_ids] = torch.where(healthy, torch.zeros_like(joint), joint).long()
        self.alpha[env_ids] = torch.where(healthy, torch.ones_like(alpha, dtype=torch.float), alpha.float())
        self.onset[env_ids] = torch.where(healthy, torch.full_like(onset, math.inf, dtype=torch.float), onset.float())

    def effectiveness(self, t: torch.Tensor) -> torch.Tensor:
        """(num_envs, 12) effectiveness at time t (seconds since reset, shape (num_envs,)).

        Called by the environment at every control step; this is the only place that turns the
        schedule into the numbers the motors are scaled with.
        """
        # Start from 'every motor healthy'.
        eff = torch.ones(self.num_envs, NUM_JOINTS, device=self.device)
        # Which environments have reached their fault onset? (never true when onset = inf)
        active = t >= self.onset
        # Indices of the environments whose fault is active.
        rows = torch.nonzero(active, as_tuple=False).squeeze(-1)
        # In each active row, write alpha into the faulty joint's column; every other entry stays 1.
        eff[rows, self.joint[rows]] = self.alpha[rows]
        return eff


def failed_status(effectiveness: torch.Tensor, threshold: float) -> torch.Tensor:
    """(num_envs, 12) float, 1 = working, 0 = failed (alpha below threshold).

    Only the reward and termination terms of the base task read this (they switch to their
    three-legged variants for a failed leg); the policy never sees it.
    """
    # alpha >= threshold counts as working: with threshold 0.3, a joint at alpha = 0.3 is still healthy.
    return (effectiveness >= threshold).float()


def status_to_per_leg(status: torch.Tensor) -> torch.Tensor:
    """(N, 12) joint-type-major status -> the base task's (N, 4 legs, 3 joints) layout."""
    # Reshape to (type, leg) = (3, 4), then swap the last two axes to (leg, type) = (4, 3).
    return status.reshape(-1, 3, 4).permute(0, 2, 1).contiguous()


class ObservationHistory:
    """The last H observation frames, flattened oldest first.

    After a reset the first frame of the new episode fills the whole buffer (as in the MuJoCo
    pilot's HistoryWrapper), so the policy never sees zero padding or frames of the previous
    episode. H = 1 returns the frame itself, so every variant shares this code path.
    """

    def __init__(self, num_envs: int, history: int, frame_dim: int, device: torch.device | str = "cpu"):
        if history < 1:
            raise ValueError("history must be >= 1")
        self.history, self.frame_dim = history, frame_dim
        # buffer[i, k] is the k-th oldest of the last H frames of environment i: shape (num_envs, H,
        # frame_dim).
        self.buffer = torch.zeros(num_envs, history, frame_dim, device=device)
        # True for environments whose next frame must fill the whole buffer (the start of an episode).
        self.needs_fill = torch.ones(num_envs, dtype=torch.bool, device=device)

    def reset(self, env_ids: torch.Tensor):
        """Mark environments whose episode just ended; the next push() refills their buffer."""
        self.needs_fill[env_ids] = True

    def push(self, frame: torch.Tensor) -> torch.Tensor:
        # Shift the window: drop the oldest frame (index 0) and append the new frame on the right.
        self.buffer = torch.cat((self.buffer[:, 1:], frame.unsqueeze(1)), dim=1)
        # Environments that have just reset: copy their first frame into all H slots.
        if self.needs_fill.any():
            fill = self.needs_fill
            self.buffer[fill] = frame[fill].unsqueeze(1).expand(-1, self.history, -1)
            self.needs_fill[:] = False
        # Flatten (num_envs, H, frame_dim) -> (num_envs, H * frame_dim), oldest frame first. The network
        # has no notion of time; it simply receives a longer input vector.
        return self.buffer.flatten(start_dim=1)


def add_frame_noise(frame: torch.Tensor, std: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Independent Gaussian sensor noise per frame entry (std broadcast over environments)."""
    # No noise requested (e.g. the noise-free ablation): return the frame unchanged.
    if not torch.any(std > 0):
        return frame
    # Independent standard-normal noise for every entry of every environment.
    noise = torch.randn(frame.shape, device=frame.device, generator=generator)
    # Scale each entry by its own std (std has shape (45,) and broadcasts over environments).
    return frame + noise * std


# ---- Corridor task: mild-to-severe fault curriculum --------------------------------------------------
# Decides which faults the PPO agent meets during training: first only mild ones, then harder ones once
# it copes (or at the latest by a fixed iteration), ending in the same mix as training without curriculum.
@dataclass
class CurriculumConfig:
    """Stage s (1-based) samples alpha ~ U(stage_alpha[s-1]) in non-replay faulty episodes; the last
    stage is the plain FaultDistribution mix (half severe). gate_bands[s-1] is the hardest part of
    stage s, whose episodes the gate looks at."""
    stage_alpha: tuple = ((0.6, 1.0), (0.3, 1.0))
    gate_bands: tuple = ((0.6, 0.8), (0.3, 0.5))
    replay_prob: float = 0.2              # faulty episodes of stages 1-2 drawn from the final mix
    check_every: int = 50                 # iterations
    window: int = 2000                    # most recent eligible episodes per check
    min_survival: float = 0.85
    min_tracking_ratio: float = 0.6       # eligible post-fault tracking / healthy tracking
    consecutive: int = 2
    min_iterations_per_stage: int = 100
    forced_by: tuple = (500, 1000)        # iteration by which stage 2 / stage 3 is reached

    @property
    def num_stages(self) -> int:
        return len(self.stage_alpha) + 1


class FaultCurriculum:
    """Performance-gated alpha curriculum, the same for all robots. Only newly sampled episodes use a new
    stage; running episodes keep their fault. No moving back down.

    The environment calls, in this order:
      sample(schedule, env_ids, dist)            at each reset (draws the next episodes' faults)
      record(...)                                for the episodes that just ended
      step(iteration)                            once per control step (checks every `check_every`
                                                 iterations, applies forced moves); returns a log dict
                                                 when a check ran, else None
    """
    def __init__(self, cfg: CurriculumConfig, num_envs: int, device: torch.device | str = "cpu"):
        self.cfg, self.device = cfg, torch.device(device)
        self.stage = 1
        self.stage_start = 0
        self.passes = 0
        self.last_check = 0
        # per environment: stage and replay flag of the running episode
        self.ep_stage = torch.ones(num_envs, dtype=torch.long, device=self.device)
        self.ep_replay = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self._clear()
        self.history: list[dict] = []

    def _clear(self):
        """Forget the gate statistics (at a stage change: earlier episodes belong to the old stage)."""
        self._elig = torch.zeros(0, 3, device=self.device)          # survived, tracking, iteration
        self._healthy = torch.zeros(0, 2, device=self.device)       # tracking, iteration

    # ---- sampling ----
    def sample(self, schedule: FaultSchedule, env_ids: torch.Tensor, dist: FaultDistribution,
               generator: torch.Generator | None = None):
        # Replay: some faulty episodes keep the final mix, so the agent sees severe faults early too.
        n = len(env_ids)
        if n == 0:
            return
        final = self.stage >= self.cfg.num_stages
        replay = (torch.rand(n, device=self.device, generator=generator) < self.cfg.replay_prob) & (not final)
        if final:
            schedule.sample(env_ids, dist, generator)
        else:
            schedule.sample(env_ids, dist, generator, alpha_override=(~replay, self.cfg.stage_alpha[self.stage - 1]))
        self.ep_stage[env_ids] = self.stage
        self.ep_replay[env_ids] = replay & schedule.has_fault[env_ids]

    # ---- episode statistics ----
    def record(self, env_ids, alpha, has_fault, fault_started, survived, post_tracking, healthy_tracking, iteration):
        """Episodes of env_ids just ended. alpha, has_fault, fault_started, survived (bool),
        post_tracking (mean kernel from onset to the scheduled end, 0 after a fall) and healthy_tracking
        (the same over the whole episode) are (n,) tensors for those episodes."""
        if self.stage >= self.cfg.num_stages or len(env_ids) == 0:
            return
        lo, hi = self.cfg.gate_bands[self.stage - 1]
        current = self.ep_stage[env_ids] == self.stage
        elig = (has_fault & ~self.ep_replay[env_ids] & fault_started & current & (alpha >= lo) & (alpha <= hi))
        it = torch.full_like(post_tracking, float(iteration))
        if elig.any():
            new = torch.stack((survived[elig].float(), post_tracking[elig], it[elig]), -1)
            self._elig = torch.cat((self._elig, new))[-self.cfg.window:]
        healthy = ~has_fault & current
        if healthy.any():
            new = torch.stack((healthy_tracking[healthy], it[healthy]), -1)
            self._healthy = torch.cat((self._healthy, new))[-4 * self.cfg.window:]

    def gate(self) -> dict:
        """Survival and tracking of the hardest episodes of this stage; passed only with a full window."""
        n = len(self._elig)
        if n == 0:
            return {"eligible": 0, "survival": float("nan"), "tracking_ratio": float("nan"), "passed": False}
        oldest = self._elig[:, 2].min()
        h = self._healthy[self._healthy[:, 1] >= oldest, 0]
        survival = self._elig[:, 0].mean().item()
        ratio = (self._elig[:, 1].mean() / h.mean()).item() if len(h) and h.mean() > 0 else float("nan")
        passed = n >= self.cfg.window and survival >= self.cfg.min_survival and ratio >= self.cfg.min_tracking_ratio
        return {"eligible": n, "survival": survival, "tracking_ratio": ratio, "passed": bool(passed)}

    def _move(self, iteration: int):
        self.stage += 1
        self.stage_start = iteration
        self.passes = 0
        self._clear()

    def step(self, iteration: int) -> dict | None:
        """Forced moves at any iteration; a gate check every `check_every` iterations."""
        c = self.cfg
        before = self.stage
        forced = False
        for target, by in enumerate(c.forced_by, start=2):
            if self.stage < target and iteration >= by:
                while self.stage < target:
                    self._move(iteration)
                forced = True
        check_due = iteration >= self.last_check + c.check_every and iteration % c.check_every == 0
        if not (check_due or forced):
            return None
        log = {"iteration": iteration, "stage_before": before, "forced": forced}
        if forced:
            log.update({"eligible": 0, "survival": float("nan"), "tracking_ratio": float("nan"), "passed": False})
        elif self.stage < c.num_stages:
            self.last_check = iteration
            g = self.gate()
            log.update(g)
            self.passes = self.passes + 1 if g["passed"] else 0
            if self.passes >= c.consecutive and iteration - self.stage_start >= c.min_iterations_per_stage:
                self._move(iteration)
        else:
            self.last_check = iteration
            log.update({"eligible": 0, "survival": float("nan"), "tracking_ratio": float("nan"), "passed": False})
        log["stage"] = self.stage
        self.history.append(log)
        return log

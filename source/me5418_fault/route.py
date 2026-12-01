"""Corridor and route controller (corridor task), goal controller, abort rule and scripted lie-down (goal task).

Pure PyTorch, no Isaac Lab imports (tests/test_route.py, tests/test_goal.py).

Each episode's corridor is the straight line through the robot's spawn point along its spawn
heading. s is the position along the centre line (forward positive), e the sideways offset (left
positive), psi the heading error (robot yaw - corridor yaw, wrapped to (-pi, pi]).

The route controller is fixed and the same in every condition. It turns (e, psi) into the velocity
command (vx, vy, yaw rate) in the body frame that the policy already receives:
    vx = v,  vy = 0,  yaw rate = clip(k_heading * (psi_d - psi), +-max_yaw_rate),  psi_d = -atan(e / lookahead)
i.e. it steers towards a point `lookahead` ahead on the centre line.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .metrics import GOAL_RADIUS, GOAL_TIME_LIMIT_S, LIE_FALL_TILT, LIE_TOTAL_S  # noqa: F401 (re-exported)

CORRIDOR_HALF_WIDTH = 0.40          # m; the corridor is 0.8 m wide


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def corridor_coordinates(pos_xy: torch.Tensor, yaw: torch.Tensor, origin_xy: torch.Tensor, corridor_yaw: torch.Tensor):
    """(s, e, psi) of robots at pos_xy (N, 2) with yaw (N,) in corridors (origin_xy (N, 2), corridor_yaw (N,))."""
    d = pos_xy - origin_xy
    c, sn = torch.cos(corridor_yaw), torch.sin(corridor_yaw)
    s = c * d[:, 0] + sn * d[:, 1]
    e = -sn * d[:, 0] + c * d[:, 1]
    return s, e, wrap_angle(yaw - corridor_yaw)


@dataclass
class RouteController:
    lookahead: float = 1.0          # m
    k_heading: float = 2.0          # 1/s
    max_yaw_rate: float = 0.3       # rad/s, the base task's training range of the yaw-rate command

    def command(self, e: torch.Tensor, psi: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
        """(N, 3) body-frame command (vx, vy, yaw rate) for offsets e, heading errors psi and speeds (N,)."""
        psi_d = -torch.atan(e / self.lookahead)
        yaw_rate = torch.clamp(self.k_heading * wrap_angle(psi_d - psi), -self.max_yaw_rate, self.max_yaw_rate)
        return torch.stack((speed, torch.zeros_like(speed), yaw_rate), dim=-1)


def yaw_from_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    """Yaw of (N, 4) quaternions (w, x, y, z), the Isaac Lab convention."""
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def tilt_from_projected_gravity(g_b: torch.Tensor) -> torch.Tensor:
    """Total trunk tilt (rad): angle between the trunk's up axis and vertical, from gravity in the body frame."""
    return torch.acos(torch.clamp(-g_b[:, 2] / g_b.norm(dim=-1).clamp(min=1e-9), -1.0, 1.0))


# ================================================================================================
# Goal task: goal, abort rule and lie-down
# ================================================================================================
# why an episode stopped travelling (env.lie_reason); 0 = still on its way
LIE_NONE, LIE_ARRIVED, LIE_TILT, LIE_NO_PROGRESS, LIE_TIME_LIMIT = 0, 1, 2, 3, 4
LIE_REASONS = ("none", "arrived", "tilt", "no_progress", "time_limit")


def goal_position(pos_xy: torch.Tensor, yaw: torch.Tensor, bearing: torch.Tensor, distance: float) -> torch.Tensor:
    """Goal `distance` from pos_xy (N, 2), at `bearing` (rad, left positive) relative to the heading yaw."""
    a = yaw + bearing
    return pos_xy + distance * torch.stack((torch.cos(a), torch.sin(a)), dim=-1)


def goal_polar(pos_xy: torch.Tensor, yaw: torch.Tensor, goal_xy: torch.Tensor):
    """Distance to the goal and heading error (goal direction - yaw, wrapped; positive: goal to the left)."""
    d = goal_xy - pos_xy
    return d.norm(dim=-1), wrap_angle(torch.atan2(d[:, 1], d[:, 0]) - yaw)


@dataclass
class GoalController:
    """Fixed outer controller: same for all policies, ground-truth pose, policy still gets a velocity command.

    yaw rate = clip(k * heading error, +-max_yaw_rate); vx falls from `speed` (goal straight ahead) to
    `min_speed` (goal abeam or behind), so the 0.83 m turning radius of 0.25 m/s at 0.3 rad/s does not
    make the robot circle the goal."""
    speed: float = 0.25
    min_speed: float = 0.10
    k_heading: float = 2.0
    max_yaw_rate: float = 0.3

    def command(self, heading_error: torch.Tensor, speed_cap: torch.Tensor | None = None) -> torch.Tensor:
        vx = self.min_speed + (self.speed - self.min_speed) * torch.clamp(torch.cos(heading_error), min=0.0)
        if speed_cap is not None:
            vx = torch.minimum(vx, speed_cap)
        yaw_rate = torch.clamp(self.k_heading * heading_error, -self.max_yaw_rate, self.max_yaw_rate)
        return torch.stack((vx, torch.zeros_like(vx), yaw_rate), dim=-1)


@dataclass
class RiskSlowdown:
    """Speed cap from measured motion only, never from fault information: `speed` at low risk, `min_speed`
    at full risk. Risk is the larger of two ramps: tilt and low-pass filtered load acceleration."""
    speed: float = 0.25
    min_speed: float = 0.15
    tilt_range: tuple[float, float] = (0.175, 0.349)    # rad, 10 to 20 deg
    acc_range: tuple[float, float] = (2.5, 5.0)         # m/s^2, filtered |a| (healthy walking: about 1.9)

    def cap(self, tilt: torch.Tensor, acc_filtered: torch.Tensor) -> torch.Tensor:
        ramp = lambda x, r: torch.clamp((x - r[0]) / (r[1] - r[0]), 0.0, 1.0)
        risk = torch.maximum(ramp(tilt, self.tilt_range), ramp(acc_filtered, self.acc_range))
        return self.speed - (self.speed - self.min_speed) * risk


class AbortRule:
    """Decides when a travelling robot gives up and lies down (evaluation only): tilt above `tilt_limit`
    for `tilt_hold_s`, mean progress towards the goal under `min_progress` over `window_s`, or the time limit."""

    def __init__(self, num_envs: int, dt: float, device, tilt_limit: float = 0.349, tilt_hold_s: float = 0.5,
                 min_progress: float = 0.05, window_s: float = 15.0, time_limit_s: float = GOAL_TIME_LIMIT_S):
        self.tilt_limit, self.min_progress, self.window_s, self.time_limit_s = tilt_limit, min_progress, window_s, time_limit_s
        self.hold_steps = int(round(tilt_hold_s / dt))
        self.window = int(round(window_s / dt))
        self.dist = torch.zeros(num_envs, self.window, device=device)      # ring buffer of distances
        self.over = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=device)   # control steps since the goal appeared
        self.k = 0

    def reset(self, env_ids: torch.Tensor):
        self.over[env_ids] = 0
        self.steps[env_ids] = 0

    def update(self, travelling: torch.Tensor, t_goal: torch.Tensor, dist: torch.Tensor, tilt: torch.Tensor) -> torch.Tensor:
        """(N,) reason code for this step (LIE_NONE if none); travelling: goal shown, not yet stopped.
        A tilt abort has priority over the others; call once per control step."""
        self.over = torch.where(travelling & (tilt > self.tilt_limit), self.over + 1, torch.zeros_like(self.over))
        self.steps = torch.where(travelling, self.steps + 1, self.steps)
        oldest = self.dist[:, self.k].clone()                               # distance one window ago
        self.dist[:, self.k] = dist
        self.k = (self.k + 1) % self.window
        # counted in steps: the slot read is valid only if it was written after the goal appeared
        slow = (self.steps > self.window) & ((oldest - dist) / self.window_s < self.min_progress)
        reason = torch.full_like(self.over, LIE_NONE)
        reason = torch.where(t_goal > self.time_limit_s, torch.full_like(reason, LIE_TIME_LIMIT), reason)
        reason = torch.where(slow, torch.full_like(reason, LIE_NO_PROGRESS), reason)
        reason = torch.where(self.over >= self.hold_steps, torch.full_like(reason, LIE_TILT), reason)
        return torch.where(travelling, reason, torch.full_like(reason, LIE_NONE))


# Folded pose (Unitree stand-down, hips set to 0), shared joint order: hips, thighs, calves. Offsets from
# the default pose (0, 0.9, -1.8) stay inside the action clip of +-1.5 rad.
LIE_POSE = [0.0] * 4 + [1.22] * 4 + [-2.44] * 4


@dataclass
class LieDownScript:
    """Zero command for settle_s (policy still acts), then joint targets move smoothly over fold_s from
    the policy's mean target over settle_s to the folded pose, and stay there. The policy keeps stepping
    on a zero command, so its last target can be a swing target; the mean puts every foot down.
    Walking PD gains throughout."""
    settle_s: float = 1.0
    fold_s: float = 2.0
    total_s: float = LIE_TOTAL_S
    rear_first: bool = False      # evaluation-only variant: rear legs fold first, same end time (did not help)
    stagger_s: float = 0.8        # rear_first only: the front legs start this much later

    def blend(self, elapsed: torch.Tensor) -> torch.Tensor:
        """Smoothstep from 0 at settle_s to 1 at settle_s + fold_s."""
        x = torch.clamp((elapsed - self.settle_s) / self.fold_s, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    def joint_blend(self, elapsed: torch.Tensor) -> torch.Tensor:
        """(N, 12) blend per joint in the shared order (hips, thighs, calves; FL, FR, RL, RR in each).
        Default: `blend` for every joint. rear_first: the rear legs fold over the first
        fold_s - stagger_s, the front legs over the last fold_s - stagger_s; both end at settle_s + fold_s."""
        if not self.rear_first:
            return self.blend(elapsed).unsqueeze(-1).expand(-1, 12)
        span = self.fold_s - self.stagger_s
        smooth = lambda x: x * x * (3.0 - 2.0 * x)                                  # noqa: E731
        rear = smooth(torch.clamp((elapsed - self.settle_s) / span, 0.0, 1.0))
        front = smooth(torch.clamp((elapsed - self.settle_s - self.stagger_s) / span, 0.0, 1.0))
        return torch.stack([front, front, rear, rear] * 3, dim=-1)


def lying_done(died: torch.Tensor, lying: torch.Tensor, tilt: torch.Tensor, tilt_limit: float = LIE_FALL_TILT) -> torch.Tensor:
    """Termination with a lie-down phase: while lying, trunk and hip contact no longer end the episode;
    only a total tilt above tilt_limit counts as a fall. Otherwise the base task's `died` stands."""
    return torch.where(lying, tilt > tilt_limit, died)

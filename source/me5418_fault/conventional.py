"""Conventional (model-based, not learned) baseline controller for the Go2: a fixed trot with Raibert foot placement,
analytic leg inverse kinematics for the swing legs and virtual-model force control for the stance legs.

It replaces the policy in the same environment: it reads the robot state, writes the same 12 actions, and its
commands go through the same action filter, PD law, motor model and fault. Like the policy it is not told the fault or
the load. Differences from the policy's information: it reads the base linear velocity (a real model-based controller
gets it from a state estimator) and the gait clock. Batched in PyTorch over all robots (N); every tensor is (N, ...).

Per control step (50 Hz):
  1. Gait clock: diagonal pairs (FL, RR) and (FR, RL) alternate; each leg is in stance for half of `period`.
  2. Kinematics: foot positions from the joint angles (forward kinematics of each 3-joint leg), expressed in a
     yaw-aligned frame built from the measured gravity direction (no yaw needed).
  3. Stance legs: each foot follows a path that slides back under the trunk at the commanded velocity, at the
     target height (inverse kinematics). On top, a desired force on the trunk from PID laws on height above the
     stance feet and yaw rate, and PD laws on roll, pitch and velocity (nominal mass `mass`) is split over the stance
     feet and turned into feedforward joint torques -J^T F (J: foot Jacobian).
  4. Swing legs: landing point by Raibert's rule p = hip + v T_stance / 2 + k (v - v_cmd); a smooth path from
     lift-off to that point with a sine-shaped foot lift; joint angles by inverse kinematics.
  5. Joint targets: swing legs the IK angles; stance legs the IK angles plus torque / Kp, so the joint PD
     (Kp = 20 Nm/rad) adds the feedforward torque. The action is the target expressed through the environment's action
     scale and filter.
"""
from __future__ import annotations

import math

import torch

# Go2 geometry (Unitree URDF, as in MuJoCo Menagerie's go2.xml): hip joint positions in the trunk frame, the lateral
# offset of the thigh joint from the hip joint, thigh and calf lengths. Leg order FL, FR, RL, RR.
HIP_XY = ((0.1934, 0.0465), (0.1934, -0.0465), (-0.1934, 0.0465), (-0.1934, -0.0465))
SIDE = (1.0, -1.0, 1.0, -1.0)
L1, L2, L3 = 0.0955, 0.213, 0.213
DIAGONAL_OFFSET = (0.0, 0.5, 0.5, 0.0)          # FL and RR together, FR and RL half a period later


def to_legs(x: torch.Tensor) -> torch.Tensor:
    """(N, 12) in the environment's type-major order (4 hips, 4 thighs, 4 calves) -> (N, 4 legs, 3 joints)."""
    return x.view(-1, 3, 4).transpose(1, 2)


def to_joints(x: torch.Tensor) -> torch.Tensor:
    """(N, 4, 3) -> (N, 12) type-major."""
    return x.transpose(1, 2).reshape(-1, 12)


def leg_fk(q: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
    """Foot position relative to the hip joint, trunk frame. q (N, 4, 3) hip, thigh, calf angles; side (4,) +1 left."""
    q1, q2, q3 = q.unbind(-1)
    L = L2 * torch.cos(q2) + L3 * torch.cos(q2 + q3)          # leg length in the thigh-calf plane
    x = -L2 * torch.sin(q2) - L3 * torch.sin(q2 + q3)
    y = side * L1 * torch.cos(q1) + L * torch.sin(q1)
    z = side * L1 * torch.sin(q1) - L * torch.cos(q1)
    return torch.stack((x, y, z), dim=-1)


def leg_jacobian(q: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
    """d foot / d q, (N, 4, 3 coordinates, 3 joints), analytic."""
    q1, q2, q3 = q.unbind(-1)
    s1, c1 = torch.sin(q1), torch.cos(q1)
    L = L2 * torch.cos(q2) + L3 * torch.cos(q2 + q3)
    dL2 = -L2 * torch.sin(q2) - L3 * torch.sin(q2 + q3)        # dL/dq2
    dL3 = -L3 * torch.sin(q2 + q3)                              # dL/dq3
    dx2 = -L2 * torch.cos(q2) - L3 * torch.cos(q2 + q3)
    dx3 = -L3 * torch.cos(q2 + q3)
    zero = torch.zeros_like(q1)
    row_x = torch.stack((zero, dx2, dx3), -1)
    row_y = torch.stack((-side * L1 * s1 + L * c1, dL2 * s1, dL3 * s1), -1)
    row_z = torch.stack((side * L1 * c1 + L * s1, -dL2 * c1, -dL3 * c1), -1)
    return torch.stack((row_x, row_y, row_z), dim=-2)


def leg_ik(p: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
    """Joint angles (N, 4, 3) that put the foot at p (relative to the hip joint, trunk frame), knee bent backwards."""
    x, y, z = p.unbind(-1)
    r2 = (y * y + z * z).clamp(min=L1 * L1 + 1e-6)
    L = torch.sqrt(r2 - L1 * L1)                                 # leg length in the thigh-calf plane
    q1 = torch.atan2(z, y) - torch.atan2(-L, side * L1)
    q1 = torch.atan2(torch.sin(q1), torch.cos(q1))
    d2 = (x * x + L * L).clamp(max=(L2 + L3 - 1e-3) ** 2)
    c3 = ((d2 - L2 * L2 - L3 * L3) / (2 * L2 * L3)).clamp(-1.0, 1.0)
    q3 = -torch.acos(c3)
    q2 = torch.atan2(-x, L) - torch.atan2(L3 * torch.sin(q3), L2 + L3 * torch.cos(q3))
    return torch.stack((q1, q2, q3), dim=-1)


def yaw_frame(gravity_b: torch.Tensor) -> torch.Tensor:
    """(N, 3, 3) matrix whose columns are the yaw-aligned frame's axes in trunk coordinates: v_b = M v_w, v_w = M^T v_b.
    z is up (minus the measured gravity direction), x is the trunk's forward axis projected onto the horizontal."""
    z = -gravity_b / gravity_b.norm(dim=-1, keepdim=True)
    ex = torch.zeros_like(z); ex[:, 0] = 1.0
    x = ex - z * z[:, :1]
    x = x / x.norm(dim=-1, keepdim=True)
    y = torch.cross(z, x, dim=-1)
    return torch.stack((x, y, z), dim=-1)


class TrotController:
    """The baseline. Call `reset(ids)` for respawned robots and `act(env)` once per control step.

    Settings were tuned by hand on flat ground with healthy robots only (never on faults): a 0.3 s trot with half of the
    hip feedforward torque kept every unloaded robot up for 15 s; integral action on height absorbs an unknown load
    (0-8 kg: 79-100 % up after 15 s instead of 0 % at 8 kg) and integral action on yaw rate removes a turning bias."""

    def __init__(self, num_envs: int, device, period: float = 0.3, swing_height: float = 0.08,
                 height: float = 0.28, mass: float = 15.0, k_raibert: float = 0.03,
                 kp_z: float = 600.0, kd_z: float = 100.0, kp_att: float = 120.0, kd_att: float = 6.0,
                 kv: float = 3.0, kw: float = 3.0, mu: float = 0.6, duty: float = 0.5, ff_hip: float = 0.5,
                 ki_z: float = 4000.0, yaw_inertia: float = 0.75, ki_w: float = 30.0):
        self.n, self.dev = num_envs, device
        self.period, self.swing_height, self.height, self.mass = period, swing_height, height, mass
        self.k_raibert, self.kp_z, self.kd_z, self.kp_att, self.kd_att = k_raibert, kp_z, kd_z, kp_att, kd_att
        self.kv, self.kw, self.mu = kv, kw, mu
        self.ki_z, self.yaw_inertia = ki_z, yaw_inertia              # height integral gain; yaw torque scale
        self.z_int = torch.zeros(num_envs, device=device)               # integral of the height error (m s)
        self.ki_w = ki_w
        self.w_int = torch.zeros(num_envs, device=device)               # integral of the yaw-rate error (rad)
        self.ff_hip = ff_hip                                            # share of the hip feedforward torque used
        self.duty = duty                                                # share of the period in stance
        self.side = torch.tensor(SIDE, device=device)
        self.hip = torch.tensor([[x, y, 0.0] for x, y in HIP_XY], device=device)
        self.offset = torch.tensor(DIAGONAL_OFFSET, device=device)
        self.liftoff = torch.zeros(num_envs, 4, 3, device=device)      # foot at lift-off, yaw frame
        self.stance_xy = torch.zeros(num_envs, 4, 2, device=device)    # stance foot path, yaw frame
        self.was_stance = torch.ones(num_envs, 4, dtype=torch.bool, device=device)
        self.started = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def reset(self, ids: torch.Tensor):
        self.was_stance[ids] = True
        self.started[ids] = False
        self.z_int[ids] = 0.0
        self.w_int[ids] = 0.0

    def act(self, env) -> torch.Tensor:
        """Actions (N, 12) for the environment `env` (the unwrapped HiddenFaultEnv or CorridorEnv)."""
        d, ids = env._robot.data, env._ids_joints_order
        q, dq = to_legs(d.joint_pos[:, ids]), to_legs(d.joint_vel[:, ids])
        q0 = to_legs(d.default_joint_pos[:, ids])
        M = yaw_frame(d.projected_gravity_b)
        Mt = M.transpose(1, 2)
        v_w = (Mt @ d.root_lin_vel_b.unsqueeze(-1)).squeeze(-1)
        w_w = (Mt @ d.root_ang_vel_b.unsqueeze(-1)).squeeze(-1)
        cmd = env._commands

        foot_b = self.hip + leg_fk(q, self.side)                                   # (N, 4, 3)
        foot_w = (Mt.unsqueeze(1) @ foot_b.unsqueeze(-1)).squeeze(-1)
        hip_w = (Mt.unsqueeze(1) @ self.hip.expand(self.n, 4, 3).unsqueeze(-1)).squeeze(-1)

        # 1. gait clock
        ph = torch.remainder(env._time_since_reset.unsqueeze(1) / self.period + self.offset, 1.0)   # (N, 4)
        stance = ph < self.duty
        s = ((ph - self.duty) / (1.0 - self.duty)).clamp(0.0, 1.0)                # swing progress
        new = ~self.started
        self.liftoff[new] = foot_w[new]
        self.stance_xy[new] = foot_w[new][..., :2]
        self.was_stance[new] = True
        self.started[:] = True
        lift = self.was_stance & ~stance
        self.liftoff[lift] = foot_w[lift]
        touch = ~self.was_stance & stance
        self.stance_xy[touch] = foot_w[touch][..., :2]
        self.was_stance = stance

        # 3. stance: desired force on the trunk, split over the stance feet (yaw frame)
        st = stance.float()
        n_st = st.sum(1, keepdim=True).clamp(min=1.0)
        h = -(foot_w[..., 2] * st).sum(1) / n_st.squeeze(1)                       # trunk height above the stance feet
        g = d.projected_gravity_b
        roll, pitch = torch.atan2(-g[:, 1], -g[:, 2]), torch.atan2(g[:, 0], -g[:, 2])
        self.z_int = (self.z_int + (self.height - h) * env.step_dt).clamp(-0.5, 0.5)
        fz = self.mass * 9.81 + self.kp_z * (self.height - h) + self.ki_z * self.z_int - self.kd_z * v_w[:, 2]
        fxy = self.mass * self.kv * (cmd[:, :2] - v_w[:, :2])
        tx = -self.kp_att * roll - self.kd_att * w_w[:, 0]
        ty = -self.kp_att * pitch - self.kd_att * w_w[:, 1]
        self.w_int = (self.w_int + (cmd[:, 2] - w_w[:, 2]) * env.step_dt).clamp(-1.0, 1.0)
        tz = self.yaw_inertia * self.kw * (cmd[:, 2] - w_w[:, 2]) + self.ki_w * self.w_int
        rel = foot_w[..., :2] - ((foot_w[..., :2] * st.unsqueeze(-1)).sum(1) / n_st).unsqueeze(1)
        rel = rel * st.unsqueeze(-1)
        sxx = (rel[..., 0] ** 2).sum(1).clamp(min=1e-3)
        syy = (rel[..., 1] ** 2).sum(1).clamp(min=1e-3)
        F = torch.zeros(self.n, 4, 3, device=self.dev)
        F[..., 2] = st * (fz.unsqueeze(1) / n_st) + tx.unsqueeze(1) * rel[..., 1] / syy.unsqueeze(1) \
            - ty.unsqueeze(1) * rel[..., 0] / sxx.unsqueeze(1)
        F[..., 2] = F[..., 2].clamp(min=0.0) * st
        F[..., :2] = st.unsqueeze(-1) * fxy.unsqueeze(1) / n_st.unsqueeze(-1)
        F[..., 0] += -tz.unsqueeze(1) * rel[..., 1] / (sxx + syy).unsqueeze(1)
        F[..., 1] += tz.unsqueeze(1) * rel[..., 0] / (sxx + syy).unsqueeze(1)
        fh = F[..., :2].norm(dim=-1, keepdim=True)
        F[..., :2] = F[..., :2] * torch.clamp(self.mu * F[..., 2:3] / fh.clamp(min=1e-6), max=1.0)
        F_b = (M.unsqueeze(1) @ F.unsqueeze(-1)).squeeze(-1)
        J = leg_jacobian(q, self.side)
        tau = -(J.transpose(-1, -2) @ F_b.unsqueeze(-1)).squeeze(-1)              # (N, 4, 3)
        tau[..., 0] = tau[..., 0] * self.ff_hip

        # 4. swing: Raibert landing point and a lifted path (yaw frame), then IK
        w = cmd[:, 2].unsqueeze(1)
        v_hip_cmd = torch.stack((cmd[:, :1] - w * hip_w[..., 1], cmd[:, 1:2] + w * hip_w[..., 0]), -1)
        v_hip = torch.stack((v_w[:, :1] - w_w[:, 2:3] * hip_w[..., 1], v_w[:, 1:2] + w_w[:, 2:3] * hip_w[..., 0]), -1)
        t_stance = self.duty * self.period
        land_xy = hip_w[..., :2] + v_hip * t_stance / 2 + self.k_raibert * (v_hip - v_hip_cmd)
        land_xy[..., 1] = land_xy[..., 1] + self.side * L1                  # the foot sits L1 outside the hip joint
        land_z = torch.full_like(land_xy[..., 0], -self.height - 0.02)
        smooth = s * s * (3 - 2 * s)
        target_w = torch.empty(self.n, 4, 3, device=self.dev)
        target_w[..., :2] = self.liftoff[..., :2] + (land_xy - self.liftoff[..., :2]) * smooth.unsqueeze(-1)
        target_w[..., 2] = self.liftoff[..., 2] + (land_z - self.liftoff[..., 2]) * smooth \
            + self.swing_height * torch.sin(math.pi * s)
        target_b = (M.unsqueeze(1) @ target_w.unsqueeze(-1)).squeeze(-1) - self.hip
        q_swing = leg_ik(target_b, self.side)

        # stance path: the foot slides back under the trunk at the commanded hip velocity, at the target height
        self.stance_xy -= v_hip_cmd * env.step_dt
        stance_w = torch.cat((self.stance_xy, torch.full_like(self.stance_xy[..., :1], -self.height)), -1)
        q_stance = leg_ik((M.unsqueeze(1) @ stance_w.unsqueeze(-1)).squeeze(-1) - self.hip, self.side)

        # 5. joint targets -> actions through the environment's scale and filter
        kp = 20.0
        q_des = torch.where(stance.unsqueeze(-1), q_stance + tau / kp, q_swing)
        u = (to_joints(q_des) - to_joints(q0)) / env.cfg.action_scale
        if env.cfg.use_filter_actions:                                             # target = scale (0.8 a + 0.2 a_prev)
            u = (u - 0.2 * env._actions) / 0.8
        return u.clamp(-env.cfg.desired_clip_actions, env.cfg.desired_clip_actions)

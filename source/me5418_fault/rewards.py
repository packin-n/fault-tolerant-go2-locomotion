"""Redesigned reward (new and replaced terms) and the Goal-task changes to the old reward.

Pure PyTorch on tensors the environment passes in (tests/test_rewards.py); env.CorridorEnv gathers
the inputs. Each term returns a value; its weight (per second) carries the sign, and the
contribution per control step is weight x value x step_dt, as in the base task. Costs are non-negative.

The new reward keeps the base task's terms listed in KEPT_BASE_TERMS (same functions, same weights
except track_ang_vel_xy_l2: -0.25 -> -0.5), drops REMOVED_BASE_TERMS (always zero with one
failed actuator), and replaces the base task's yaw-rate kernel (sigma 0.25) and tilt term (with its
+-0.05 rad pitch target after a fault) by track_ang_vel_z_strict and track_orientation_level.
"""
from __future__ import annotations

import torch

# weights per second; sign convention: cost terms have negative weights
NEW_TERM_WEIGHTS = {
    "track_ang_vel_z_strict": 1.0,      # replaces base-task track_ang_vel_z_exp (0.5, sigma 0.25)
    "corridor_offset": -0.5,            # new
    "track_orientation_level": -8.0,    # replaces base-task track_orientation_l2 (-5, fault pitch target)
    "load_acc_l2": -0.02,               # new, tentative
    "belly_clearance": -400.0,          # new; -100 at 0.20 m before a pilot fix on 30 Oct
    "failed_thigh_contact": -1.0,       # new, tentative, soft
}
COST_TERMS = {"corridor_offset", "track_orientation_level", "load_acc_l2", "belly_clearance", "failed_thigh_contact"}

# base-task terms kept in the new reward: name -> base-task cfg weight attribute (values from the cfg)
KEPT_BASE_TERMS = {
    "track_lin_vel_xy_exp": "lin_vel_reward_scale",                    # 2.0, x1.5 after a fault
    "track_ang_vel_xy_l2": "ang_vel_reward_scale",                     # -0.25 -> -0.5 (set in the cfg)
    "com_support_polygon": "com_support_polygon_reward_scale",         # 1.0, true masses incl. the load
    "track_height_exp": "height_reward_scale",
    "track_lin_vel_z_l2": "z_vel_reward_scale",
    "feet_air_time": "feet_air_time_reward_scale",
    "feet_air_time_variance": "feet_air_time_variance_reward_scale",
    "feet_height_clearance_aperiodic": "feet_height_clearance_aperiodic_reward_scale",
    "feet_slide": "feet_slide_reward_scale",
    "feet_to_hip_distance_l2": "feet_to_hip_distance_reward_scale",
    "stance_contact_suggestion": "stance_contact_suggestion_reward_scale",
    "undesired_contacts": "undersired_contact_reward_scale",
    "action_rate_l2": "action_rate_reward_scale",
    "action_smoothness_l2": "action_smoothness_reward_scale",
    "joints_torques_l2": "joints_torque_reward_scale",
    "joints_acc_l2": "joints_accel_reward_scale",
    "joints_energy_l1": "joints_energy_reward_scale",
    "feet_vertical_surface_contacts": "feet_vertical_surface_contacts_reward_scale",
}
REPLACED_BASE_TERMS = ("track_ang_vel_z_exp", "track_orientation_l2")
REMOVED_BASE_TERMS = ("joints_hip_pos_l2", "joints_thigh_pos_l2", "joints_calf_pos_l2",
                          "two_legs_track_height_exp", "periodic_contact_suggestion", "feet_height_clearance_periodic")

# Run S2 (defined, not trained): two changes to the old reward. No new reward function.
STAGE2_LOAD_ACC_WEIGHT = -0.02     # existing load_acc_l2 term, added to the old reward
STAGE2_ENERGY_WEIGHT = -3e-3       # base-task joints_energy_l1 weight (-1e-4 in the old reward)

# Runs R1, R2 and C1: changes to the old reward. C1 uses only the contact penalty.
R1_FALL_PENALTY = -10.0            # once per fall, not per second
R2_DEAD_CALF_CONTACT_WEIGHT = -2.0 # per second

YAW_SIGMA2 = 0.05                 # strict turn-rate kernel exp(-err^2 / 0.05)
FAULT_TRACKING_GAIN = 1.5         # as in the base task: tracking x1.5 while one leg is failed (alpha < 0.3)
CORRIDOR_HALF_WIDTH = 0.40
CORRIDOR_COST_CAP = 4.0
BELLY_MIN_HEIGHT = 0.25          # 0.20 before the pilot fix: no pull back up from a 0.18 m crouch


def track_ang_vel_z_strict(cmd_yaw_rate, yaw_rate, one_leg_failed):
    value = torch.exp(-torch.square(cmd_yaw_rate - yaw_rate) / YAW_SIGMA2)
    return torch.where(one_leg_failed, value * FAULT_TRACKING_GAIN, value)


def corridor_offset(e, on_corridor):
    """min((e / 0.40)^2, 4) for robots on the corridor task, 0 for robots on random commands."""
    return torch.clamp(torch.square(e / CORRIDOR_HALF_WIDTH), max=CORRIDOR_COST_CAP) * on_corridor


def track_orientation_level(roll, pitch, terrain_pitch):
    """roll^2 + (terrain pitch - pitch)^2 with Euler angles as in the base task, target always level."""
    wrap = lambda a: torch.atan2(torch.sin(a), torch.cos(a))
    return torch.square(wrap(roll)) + torch.square(terrain_pitch - wrap(pitch))


def load_acc_l2(v_now, v_prev, dt, valid):
    """|a|^2 of the trunk IMU point, a = change of its world velocity over one control step / dt
    (kinematic acceleration, no gravity; 0 on the first step after a reset)."""
    return torch.square((v_now - v_prev) / dt).sum(-1) * valid


def belly_clearance(height):
    return torch.square(torch.clamp(BELLY_MIN_HEIGHT - height, min=0.0))


def failed_thigh_contact(thigh_contact, leg_failed):
    """1 if the thigh of a failed leg (a joint below alpha 0.3) is in contact, else 0.

    thigh_contact, leg_failed: (N, 4) bool, legs FL, FR, RL, RR. The base task's undesired_contacts masks
    exactly these contacts out; thigh contacts of working legs stay penalized there."""
    return (thigh_contact & leg_failed).any(-1).float()


def without_fault_gain(value, one_leg_failed):
    """A base-task tracking term (x1.5 while one leg is failed) with that gain taken out."""
    return torch.where(one_leg_failed, value / FAULT_TRACKING_GAIN, value)


def dead_calf_contact(leg_contact, calf_effectiveness, threshold):
    """1 if any ground contact touches a leg whose calf is below the failed threshold, else 0.

    leg_contact: (N, 4) bool, foot, calf link or thigh in contact; calf_effectiveness: (N, 4); legs FL, FR, RL, RR."""
    return (leg_contact & (calf_effectiveness < threshold)).any(-1).float()

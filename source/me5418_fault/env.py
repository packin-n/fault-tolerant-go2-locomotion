"""Hidden-fault Go2 environment: the base task's FaultLocomotionEnv with our fault model and observation.

Only four methods are overridden; rewards, terminations, commands, randomization and the scene
are the base task's. Per control step the order is (Isaac Lab DirectRLEnv.step):
    _pre_physics_step  -> set this step's actuator effectiveness from the fault schedule
    physics x decimation, _get_dones, _get_rewards (read the fault status), _reset_idx
    _get_observations  -> 45-D frame + noise -> history (-> + effectiveness for the oracle)
"""
from __future__ import annotations

import isaaclab.utils.math as math_utils
import torch
from .base import custom_events, custom_observations, custom_rewards
from .base.fault_locomotion_env import FaultLocomotionEnv

from . import rewards as p4
from .env_cfg import CorridorGo2EnvCfg, HiddenFaultGo2FlatEnvCfg
from .fault_model import (
    FRAME_DIM, JOINT_TYPES, LEGS, CurriculumConfig, FaultCurriculum, FaultDistribution, FaultSchedule,
    ObservationHistory, add_frame_noise, failed_status, status_to_per_leg,
)
from .metrics import GOAL_DISTANCE, GOAL_RADIUS, GRAVITY, TRACK_SIGMA2
from .payload import PAYLOAD_DIM
from .route import (
    LIE_ARRIVED, LIE_NONE, LIE_POSE, LIE_TIME_LIMIT, AbortRule, GoalController, LieDownScript, RiskSlowdown, RouteController,
    corridor_coordinates, goal_polar, goal_position, lying_done, tilt_from_projected_gravity, yaw_from_quat_wxyz,
)
from .terrain import TEACHER_PAYLOAD_SCALE, height_scan, sample_terrain_levels, teacher_observation, terrain_columns


class HiddenFaultEnv(FaultLocomotionEnv):
    cfg: HiddenFaultGo2FlatEnvCfg

    def __init__(self, cfg: HiddenFaultGo2FlatEnvCfg, render_mode: str | None = None, **kwargs):
        # Build the scene, the robot and the sensors with the base task first.
        super().__init__(cfg, render_mode, **kwargs)
        # Fault state of every environment (joint, alpha, onset), and the distribution that new faults are
        # drawn from.
        self._fault = FaultSchedule(self.num_envs, self.device)
        self._fault_dist = FaultDistribution(
            fault_prob=cfg.fault_prob, severe_prob=cfg.fault_severe_prob,
            severe_max=cfg.fault_severe_max, onset_range_s=tuple(cfg.fault_onset_range_s))
        # Buffer of the last H frames (H = cfg.history_length; 1 for P1, P2, P4).
        self._history = ObservationHistory(self.num_envs, cfg.history_length, FRAME_DIM, self.device)
        # Sensor-noise std for the 45 frame entries, scaled by frame_noise_level (0 switches the noise
        # off).
        self._noise_std = torch.tensor(cfg.frame_noise_std, device=self.device) * cfg.frame_noise_level
        # Seconds since the current episode started, per environment; compared with the onset.
        self._time_since_reset = torch.zeros(self.num_envs, device=self.device)
        # Current 12-D effectiveness per environment (1 = healthy); read by the oracle input and the
        # critic.
        self.effectiveness = torch.ones(self.num_envs, 12, device=self.device)
        self.clean_frame = torch.zeros(self.num_envs, FRAME_DIM, device=self.device)   # noise-free copy of the last frame (decoding test)
        # actuator column of each leg, per joint type (shared joint order: type major, leg minor)
        self._leg_columns = {t: torch.tensor([self._actuator_leg_ids[t][leg] for leg in LEGS], device=self.device)
                             for t in JOINT_TYPES}
        # None during training; during evaluation a dict with a fixed fault and command for every
        # environment (see set_evaluation_episodes).
        self._eval_episodes: dict | None = None

    # ---- evaluation hook ------------------------------------------------------------------------
    def set_evaluation_episodes(self, joint, alpha, onset, commands):
        """Fix every environment's fault (joint < 0 = healthy), onset (s) and (vx, vy, yaw) command.
        Applies from the next reset on; episodes then start at t = 0 (no random episode offsets)."""
        # Convert the python lists into tensors on the simulation device, with the right dtype.
        as_t = lambda x, dt: torch.as_tensor(x, device=self.device, dtype=dt)
        self._eval_episodes = {"joint": as_t(joint, torch.long), "alpha": as_t(alpha, torch.float),
                               "onset": as_t(onset, torch.float), "commands": as_t(commands, torch.float)}

    # ---- fault application ----------------------------------------------------------------------
    def _apply_fault(self):
        """Write the current fault into the simulator (called at every control step and after every reset).

        Computes the effectiveness for the current time, gives each actuator group its slice, and updates the
        per-leg "failed" flag that the reward reads. The policy never sees any of this.
        """
        # (num_envs, 12): 1 everywhere, except alpha at the faulty joint once its onset has passed.
        self.effectiveness = self._fault.effectiveness(self._time_since_reset)
        # The simulator keeps one actuator group per joint type (hip, thigh, calf), each with one column
        # per leg. Entries 4*i .. 4*i+3 of the 12-vector belong to that group; FaultyPaceDCMotor
        # multiplies its torque by them. This line is where the physics learns about the fault.
        for i, jtype in enumerate(JOINT_TYPES):
            self._robot.actuators[jtype].effectiveness[:, self._leg_columns[jtype]] = self.effectiveness[:, 4 * i:4 * i + 4]
        # Binary 'failed' flag (alpha below the threshold), for the reward and termination only.
        status = failed_status(self.effectiveness, self.cfg.fault_failed_threshold)
        # Reshape to the base task's (num_envs, 4 legs, 3 joints) layout.
        self._per_leg_joint_status = status_to_per_leg(status)

    def _pre_physics_step(self, actions: torch.Tensor):
        """Called once per control step, before the physics substeps."""
        self._apply_fault()                      # fault state for the physics steps that follow
        # The base class stores the previous actions (for the smoothness reward terms) and clips the
        # action; the motor model then turns it into torques.
        super()._pre_physics_step(actions)
        # Advance the episode clock by one control step (0.02 s).
        self._time_since_reset += self.step_dt

    def _reset_idx(self, env_ids: torch.Tensor | None):
        """Called for the environments whose episode just ended (all of them at the very start).

        Draws a new fault (training) or applies the scripted one (evaluation), restarts the episode clock and
        marks the history buffer for refilling.
        """
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        super()._reset_idx(env_ids)              # base-task reset: pose, randomization, command (its failure sampler is disabled in env_cfg.py)
        # A new episode starts: restart the clock.
        self._time_since_reset[env_ids] = 0.0
        # Training: draw a random fault from the distribution. Evaluation: use the scripted fault and
        # command of each environment and start at t = 0.
        if self._eval_episodes is None:
            self._fault.sample(env_ids, self._fault_dist)
        else:
            ev = self._eval_episodes
            self._fault.set(env_ids, ev["joint"][env_ids], ev["alpha"][env_ids], ev["onset"][env_ids])
            self.episode_length_buf[env_ids] = 0
            self._commands[env_ids] = ev["commands"][env_ids]
        # The next frame fills the whole history buffer.
        self._history.reset(env_ids)
        # So that the first observation of the new episode already uses the new fault state.
        self._apply_fault()

    # ---- observation ----------------------------------------------------------------------------
    def _update_commands(self):
        custom_events._get_new_random_commands(self)      # base-task command schedule
        if self._eval_episodes is not None:
            self._commands[:] = self._eval_episodes["commands"]

    def _oracle_inputs(self) -> torch.Tensor:
        """Appended to the policy observation of the oracle variant."""
        return self.effectiveness

    def _extra_critic_inputs(self) -> torch.Tensor:
        """Privileged critic inputs after the base task's (true effectiveness, base linear velocity)."""
        return torch.cat((self.effectiveness, self._robot.data.root_lin_vel_b), dim=-1)

    def _get_observations(self) -> dict:
        self._update_commands()
        q_ids = self._ids_joints_order
        data = self._robot.data
        frame = torch.cat((
            data.root_ang_vel_b,
            data.projected_gravity_b,
            self._commands,
            data.joint_pos[:, q_ids] - data.default_joint_pos[:, q_ids],
            data.joint_vel[:, q_ids],
            self._actions,
        ), dim=-1)
        self.clean_frame = frame
        obs = self._history.push(add_frame_noise(frame, self._noise_std))
        if self.cfg.oracle:
            obs = torch.cat((obs, self._oracle_inputs()), dim=-1)
        critic = torch.cat((obs, custom_observations._get_privileged_observation(self),
                            self._extra_critic_inputs()), dim=-1)
        return {"policy": obs, "critic": critic}



class CorridorEnv(HiddenFaultEnv):
    """Load-carrying corridor task (env_cfg.CorridorGo2EnvCfg). All load-carrying policies train here.

    On top of HiddenFaultEnv:
    * corridor per episode (spawn point and heading); route-controller commands for corridor episodes;
    * critic: + load and corridor offset / heading error; oracle policy: + effectiveness and load;
    * reward: the base task's (cfg.new_reward False) or the redesigned reward; in both cases the corridor-task terms
      are logged as Episode_Diag/<term> (values per second, unweighted), so conditions can be compared;
    * optional alpha curriculum; per-episode gate statistics are accumulated in _get_rewards;
    * Goal evaluation (set_goal_evaluation): goal at the onset,
      goal controller, abort rule, scripted lie-down, and the lie-down override of _get_dones.
    """
    cfg: CorridorGo2EnvCfg

    def __init__(self, cfg: CorridorGo2EnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        n, dev = self.num_envs, self.device
        if not hasattr(self, "_payload"):                        # no payload event configured
            self._payload = torch.zeros(n, PAYLOAD_DIM, device=dev)
        # Fixed outer loop: the route controller turns corridor position into the velocity command the policy reads.
        self._route = RouteController(cfg.route_lookahead, cfg.route_k_heading, cfg.route_max_yaw_rate)
        # One straight corridor per episode: origin and heading at the spawn point, target speed, on/off.
        self._corr_origin = torch.zeros(n, 2, device=dev)
        self._corr_yaw = torch.zeros(n, device=dev)
        self._corr_speed = torch.full((n,), 0.25, device=dev)
        self._on_corridor = torch.ones(n, dtype=torch.bool, device=dev)
        self.corridor_s = torch.zeros(n, device=dev)
        self.corridor_e = torch.zeros(n, device=dev)
        self.corridor_psi = torch.zeros(n, device=dev)
        self._corridor_eval = False
        self._goal_eval = False
        # load acceleration at the trunk IMU point, from the change of its velocity over one control step
        self._imu_offset_b = torch.tensor(cfg.imu.offset.pos, device=dev).repeat(n, 1)
        self._imu_prev_vel = torch.zeros(n, 3, device=dev)
        self._imu_valid = torch.zeros(n, device=dev)
        # per-episode statistics for the curriculum gate: summed tracking after the fault and over the whole episode
        self._track_post_sum = torch.zeros(n, device=dev)
        self._track_all_sum = torch.zeros(n, device=dev)
        self._ep_start_buf = torch.zeros(n, dtype=torch.long, device=dev)
        self._ep_started = torch.zeros(n, dtype=torch.bool, device=dev)
        # Alpha curriculum (fault_model.py): decides which faults the PPO agent meets as training goes on.
        self._curriculum = FaultCurriculum(CurriculumConfig(), n, dev) if cfg.curriculum else None
        self._curriculum_log: dict | None = None
        # logged corridor-task terms (unweighted values, also for the old reward)
        self._diag_sums = {k: torch.zeros(n, device=dev) for k in p4.NEW_TERM_WEIGHTS}
        if cfg.new_reward:
            for k in p4.REPLACED_BASE_TERMS + p4.REMOVED_BASE_TERMS:
                self._episode_sums.pop(k, None)
            for k in p4.NEW_TERM_WEIGHTS:
                self._episode_sums[k] = torch.zeros(n, device=dev)
        else:
            # Old reward: only terms that a run really adds get a log entry (weight 0 = term switched off).
            added = {"load_acc_l2": cfg.old_reward_load_acc_weight, "fall_penalty": cfg.fall_penalty,
                     "dead_calf_contact": cfg.dead_calf_contact_weight}
            for k, w in added.items():
                if w != 0.0:
                    self._episode_sums[k] = torch.zeros(n, device=dev)
        # per-step values for the evaluation script
        self.load_acc = torch.zeros(n, device=dev)
        self.trunk_height = torch.zeros(n, device=dev)
        self.thigh_contact = torch.zeros(n, 4, dtype=torch.bool, device=dev)
        self.calf_contact = torch.zeros(n, 4, dtype=torch.bool, device=dev)     # diagnostic only (not rewarded)
        self._calf_contact_sensor_ids, _ = self._contact_sensor.find_bodies(
            ["FL_calf", "FR_calf", "RL_calf", "RR_calf"], preserve_order=True)
        # rough ground (run E1, or rough evaluation of any corridor policy): tile per episode
        gen = self._terrain.cfg.terrain_generator
        self.rough = gen is not None
        self.terrain_columns = terrain_columns({k: v.proportion for k, v in gen.sub_terrains.items()},
                                               gen.num_cols) if self.rough else []
        self._eval_terrain: dict | None = None

    # ---- evaluation hook ----------------------------------------------------------------------
    def set_corridor_evaluation(self, joint, alpha, onset, speed: float = 0.25):
        """Fixed faults as set_evaluation_episodes; every robot follows its corridor at `speed`."""
        self.set_evaluation_episodes(joint, alpha, onset, commands=[[speed, 0.0, 0.0]] * len(joint))
        self._corridor_eval = True
        self._eval_speed = speed

    def set_goal_evaluation(self, joint, alpha, onset, bearing, speed: float = 0.25, lie_down: bool = True,
                            slowdown: bool = False, lie_rear_first: bool = False):
        """Goal task: as set_corridor_evaluation until `onset`; there a goal appears at `bearing` (rad, left
        positive) from the robot's heading, also in healthy episodes (the fault schedule keeps no onset for
        those). After arrival, an abort (lie_down only) or the time limit the robot stops; with `lie_down`
        it folds down. Call after apply_payload."""
        n, dev = self.num_envs, self.device
        self.set_corridor_evaluation(joint, alpha, onset, speed)
        self._goal_eval = True
        self._lie_enabled = lie_down
        self._goal_onset = torch.as_tensor(onset, device=dev, dtype=torch.float)
        self._goal_bearing = torch.as_tensor(bearing, device=dev, dtype=torch.float)
        self._goal_ctrl = GoalController(speed=speed, max_yaw_rate=self.cfg.route_max_yaw_rate)
        self._slowdown = RiskSlowdown(speed=speed) if slowdown else None
        self._abort = AbortRule(n, self.step_dt, dev)
        self._lie = LieDownScript(rear_first=lie_rear_first)
        self._lie_pose = torch.tensor(LIE_POSE, device=dev)
        self._goal_xy = torch.zeros(n, 2, device=dev)
        self.goal_on = torch.zeros(n, dtype=torch.bool, device=dev)
        self.goal_dist = torch.zeros(n, device=dev)
        self.lie_reason = torch.full((n,), LIE_NONE, dtype=torch.long, device=dev)
        self.lie_t0 = torch.full((n,), float("inf"), device=dev)
        self._lie_q0 = torch.zeros(n, 12, device=dev)        # sum of policy targets, then the fold's start
        self._lie_settle_steps = torch.zeros(n, device=dev)
        self._lie_folding = torch.zeros(n, dtype=torch.bool, device=dev)
        self._acc_filtered = torch.zeros(n, device=dev)
        # the load point (trunk CoM + box offset) in the trunk link frame; the specific force is taken there
        body = self._robot.body_names.index("base")
        com = self._payload_default_com[:, body, :3].to(dev)
        height = self.cfg.events.trunk_payload.params["dist"].height
        self._box_offset_b = com + torch.cat((self._payload[:, 1:3], torch.full((n, 1), height, device=dev)), dim=-1)
        self._box_prev_vel = torch.zeros(n, 3, device=dev)
        self.box_force_b = torch.zeros(n, 3, device=dev)
        self.trunk_contact = torch.zeros(n, dtype=torch.bool, device=dev)

    def goal_signals(self, dones: torch.Tensor) -> dict:
        """One control step's state for metrics.GoalRecorder.update, as NumPy arrays."""
        d, c = self._robot.data, self._contact_sensor.data
        ids = self._ids_joints_order
        force = lambda sensor_ids: c.net_forces_w_history[:, :, sensor_ids].norm(dim=-1).mean(1)
        signals = dict(
            fell=dones.bool() & self.reset_terminated, goal_on=self.goal_on, reason=self.lie_reason, lie_t0=self.lie_t0,
            dist=self.goal_dist, xy=d.root_link_pos_w[:, :2], tilt=tilt_from_projected_gravity(d.projected_gravity_b),
            height=self.trunk_height, speed=d.root_link_lin_vel_w.norm(dim=-1), acc2=self.load_acc, force_b=self.box_force_b,
            trunk_contact=self.trunk_contact, thigh_f=force(self._thigh_contact_sensor_ids),
            calf_f=force(self._calf_contact_sensor_ids),
            foot_contact=c.net_forces_w[:, self._feet_contact_sensor_ids].norm(dim=-1) > 1.0,
            foot_speed=d.body_lin_vel_w[:, self._feet_ids_robot, :2].norm(dim=-1), torque=d.applied_torque[:, ids],
            power=(d.applied_torque[:, ids] * d.joint_vel[:, ids]).abs().sum(-1))
        return {k: v.cpu().numpy() for k, v in signals.items()}

    def set_terrain_evaluation(self, column, level):
        """Rough ground: fix every environment's tile (column = sub-terrain type, level = difficulty row)."""
        as_t = lambda x: torch.as_tensor(x, device=self.device, dtype=torch.long)
        self._eval_terrain = {"column": as_t(column), "level": as_t(level)}

    def _place_on_terrain(self, env_ids):
        """Move the robots just reset by the base task to their tile: evaluation tiles if set, else the
        base task's column of the robot and a level from its fault (healthy: any level, faulty: lower
        half; the base task picks the level from its own failure type, always 'healthy' in our task)."""
        t = self._terrain
        if self._eval_terrain is not None:
            t.terrain_types[env_ids] = self._eval_terrain["column"][env_ids]
            t.terrain_levels[env_ids] = self._eval_terrain["level"][env_ids]
        else:
            t.terrain_levels[env_ids] = sample_terrain_levels(self._fault.has_fault[env_ids], t.max_terrain_level)
        t.env_origins[env_ids] = t.terrain_origins[t.terrain_levels[env_ids], t.terrain_types[env_ids]]
        pose = torch.cat((self._robot.data.default_root_state[env_ids, :3] + t.env_origins[env_ids],
                          self._robot.data.root_link_quat_w[env_ids]), dim=-1)    # keep the base task's random yaw
        self._robot.write_root_pose_to_sim(pose, env_ids)

    # ---- reset ----------------------------------------------------------------------------------
    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        # Curriculum: first count the episodes that just ended, while their faults are still known ...
        if self._curriculum is not None and self._eval_episodes is None:
            self._record_episodes(env_ids)
        super()._reset_idx(env_ids)
        n = len(env_ids)
        # ... then replace the fault that HiddenFaultEnv just drew by one from the current curriculum stage.
        if self._curriculum is not None and self._eval_episodes is None:
            self._curriculum.sample(self._fault, env_ids, self._fault_dist)
            self._apply_fault()
        if self.rough:
            self._place_on_terrain(env_ids)
        # corridor: the line through the spawn point along the spawn heading
        self._corr_origin[env_ids] = self._robot.data.root_link_pos_w[env_ids, :2]
        self._corr_yaw[env_ids] = yaw_from_quat_wxyz(self._robot.data.root_link_quat_w[env_ids])
        if self._corridor_eval:
            self._on_corridor[env_ids] = True
            self._corr_speed[env_ids] = self._eval_speed
        elif self._eval_episodes is not None:
            self._on_corridor[env_ids] = False                       # Flat-walking style fixed commands
        else:
            # Training: 80 % of the episodes follow the corridor, 20 % keep the random commands.
            self._on_corridor[env_ids] = torch.rand(n, device=self.device) >= self.cfg.random_command_prob
            lo, hi = self.cfg.corridor_speed_range
            self._corr_speed[env_ids] = lo + torch.rand(n, device=self.device) * (hi - lo)
        self._imu_valid[env_ids] = 0.0
        if self._goal_eval:
            self.goal_on[env_ids] = False
            self.lie_reason[env_ids] = LIE_NONE
            self.lie_t0[env_ids] = float("inf")
            self._lie_folding[env_ids] = False
            self._lie_q0[env_ids] = 0.0
            self._lie_settle_steps[env_ids] = 0.0
            self._acc_filtered[env_ids] = 0.0
            self._abort.reset(env_ids)
        self._track_post_sum[env_ids] = 0.0
        self._track_all_sum[env_ids] = 0.0
        self._ep_start_buf[env_ids] = self.episode_length_buf[env_ids]
        self._ep_started[env_ids] = True
        # logging (the base task rebuilt extras["log"] in its _reset_idx)
        log = self.extras.setdefault("log", {})
        for key in self._diag_sums:
            log["Episode_Diag/" + key] = (self._diag_sums[key][env_ids].mean() / self.max_episode_length_s)
            self._diag_sums[key][env_ids] = 0.0
        log["Episode_Diag/on_corridor_frac"] = self._on_corridor.float().mean()
        if self._curriculum is not None:
            c = self._curriculum
            log["Curriculum/stage"] = float(c.stage)
            if self._curriculum_log is not None:
                for k in ("eligible", "survival", "tracking_ratio"):
                    v = self._curriculum_log[k]
                    log[f"Curriculum/{k}"] = 0.0 if v != v else float(v)
                log["Curriculum/forced"] = float(self._curriculum_log["forced"])

    def _record_episodes(self, env_ids):
        """Gate statistics of the episodes that just ended (before their faults are resampled)."""
        ids = env_ids[self._ep_started[env_ids]]
        if len(ids) == 0:
            return
        f = self._fault
        dt = self.step_dt
        onset_step = torch.ceil(f.onset[ids] / dt)
        sched_end = (self.max_episode_length - self._ep_start_buf[ids]).float()     # scheduled steps
        has = f.has_fault[ids]
        started = has & (self._time_since_reset[ids] > f.onset[ids])
        post_steps = (sched_end - onset_step).clamp(min=1.0)
        self._curriculum.record(
            ids, f.alpha[ids], has, started, ~self.reset_terminated[ids],
            self._track_post_sum[ids] / post_steps, self._track_all_sum[ids] / sched_end.clamp(min=1.0),
            self.common_step_counter // self.cfg.curriculum_steps_per_iteration)

    # ---- commands and observation ---------------------------------------------------------------
    def _update_corridor_state(self):
        d = self._robot.data
        self.corridor_s, self.corridor_e, self.corridor_psi = corridor_coordinates(
            d.root_link_pos_w[:, :2], yaw_from_quat_wxyz(d.root_link_quat_w), self._corr_origin, self._corr_yaw)

    def _update_commands(self):
        if self._eval_episodes is None or not self._corridor_eval:
            super()._update_commands()
        self._update_corridor_state()
        # The command is computed from the true pose; the policy only reads the resulting velocity command.
        route = self._route.command(self.corridor_e, self.corridor_psi, self._corr_speed)
        on = self._on_corridor
        self._commands[on] = route[on]
        if self._goal_eval:
            self._update_goal_commands()

    def _update_goal_commands(self):
        """Goal, stop decision and command of this control step (route command until the goal appears)."""
        d = self._robot.data
        pos, yaw = d.root_link_pos_w[:, :2], yaw_from_quat_wxyz(d.root_link_quat_w)
        tilt = tilt_from_projected_gravity(d.projected_gravity_b)
        t = self._time_since_reset
        appear = ~self.goal_on & (t >= self._goal_onset)
        if appear.any():
            self._goal_xy[appear] = goal_position(pos[appear], yaw[appear], self._goal_bearing[appear], GOAL_DISTANCE)
            self.goal_on |= appear
        self.goal_dist, heading_error = goal_polar(pos, yaw, self._goal_xy)
        t_goal = t - self._goal_onset
        travelling = self.goal_on & (self.lie_reason == LIE_NONE)
        reason = self._abort.update(travelling, t_goal, self.goal_dist, tilt)
        if not self._lie_enabled:                                       # standing test: only the time limit stops
            reason = torch.where(reason == LIE_TIME_LIMIT, reason, torch.zeros_like(reason))
        reason = torch.where(travelling & (self.goal_dist <= GOAL_RADIUS), torch.full_like(reason, LIE_ARRIVED), reason)
        stop = reason != LIE_NONE
        self.lie_reason[stop] = reason[stop]
        self.lie_t0[stop] = t[stop]
        cap = None
        if self._slowdown is not None:
            self._acc_filtered += (self.load_acc.sqrt() - self._acc_filtered) * self.step_dt   # 1 s low-pass
            cap = self._slowdown.cap(tilt, self._acc_filtered)
        cmd = self._goal_ctrl.command(heading_error, cap)
        self._commands[self.goal_on] = cmd[self.goal_on]
        self._commands[self.lie_reason != LIE_NONE] = 0.0

    def _pre_physics_step(self, actions: torch.Tensor):
        super()._pre_physics_step(actions)
        if self._goal_eval and self._lie_enabled:
            self._apply_lie_down_targets()

    def _apply_lie_down_targets(self):
        """Stopped robots: after the settling time, replace the policy's joint targets by the fold."""
        elapsed = self._time_since_reset - self.lie_t0
        stopped = self.lie_reason != LIE_NONE
        folding = stopped & (elapsed >= self._lie.settle_s)
        settling = stopped & ~folding
        self._lie_q0[settling] += self._processed_actions[settling]
        self._lie_settle_steps[settling] += 1.0
        start = folding & ~self._lie_folding
        self._lie_q0[start] /= self._lie_settle_steps[start].clamp(min=1.0).unsqueeze(-1)
        self._lie_folding |= start
        w = self._lie.joint_blend(elapsed)
        target = (1.0 - w) * self._lie_q0 + w * self._lie_pose
        self._processed_actions = torch.where(folding.unsqueeze(-1), target, self._processed_actions)

    def _get_dones(self):
        died, time_out = super()._get_dones()
        if self._goal_eval and self._lie_enabled:
            tilt = tilt_from_projected_gravity(self._robot.data.projected_gravity_b)
            died = lying_done(died, self.lie_reason != LIE_NONE, tilt)
        return died, time_out

    def _oracle_inputs(self) -> torch.Tensor:
        if not self.cfg.teacher:
            return torch.cat((self.effectiveness, self._payload), dim=-1)
        return self._teacher_extras()

    def _teacher_extras(self) -> torch.Tensor:
        """Run T1's privileged inputs (187): effectiveness, scaled load, base linear velocity and the height
        scan, all noise-free."""
        scanner = self._height_scanner2.data
        payload = self._payload * torch.tensor(TEACHER_PAYLOAD_SCALE, device=self.device)
        return torch.cat((self.effectiveness, payload, self._robot.data.root_lin_vel_b,
                          height_scan(scanner.pos_w[:, 2], scanner.ray_hits_w[..., 2])), dim=-1)

    def _get_observations(self) -> dict:
        obs = super()._get_observations()
        if self.cfg.distill:
            # Distillation: the student acts on "policy" (the noisy 45-D frame); the frozen teacher T1 reads
            # "teacher", built exactly as T1's own policy input (same noisy frame, then the privileged inputs).
            obs["teacher"] = teacher_observation(obs["policy"], self._teacher_extras())
        return obs

    def _extra_critic_inputs(self) -> torch.Tensor:
        """Critic only: true effectiveness 12, base velocity 3, load 3, corridor offset and heading error 2."""
        on = self._on_corridor.float()
        corridor = torch.stack((self.corridor_e.clamp(-1.0, 1.0) * on, self.corridor_psi * on), dim=-1)
        return torch.cat((super()._extra_critic_inputs(), self._payload, corridor), dim=-1)

    # ---- reward ---------------------------------------------------------------------------------
    def _terrain_pitch_and_height(self):
        """Terrain pitch and mean ground height under the trunk, as the base task's orientation/height terms."""
        hs = torch.clip(torch.nan_to_num(self._height_scanner.data.ray_hits_w[..., 2], nan=0.0, posinf=1.0, neginf=-1.0),
                        min=-5, max=5)
        res = self._height_scanner.cfg.pattern_cfg.resolution
        nx = int(round(self._height_scanner.cfg.pattern_cfg.size[0] / res)) + 1
        half = int(nx / 2)
        cols_back = (torch.arange(0, hs.shape[1], nx).unsqueeze(1) + torch.arange(half)).flatten().to(hs.device)
        cols_front = (torch.arange(half, hs.shape[1], nx).unsqueeze(1) + torch.arange(half)).flatten().to(hs.device)
        delta_z = hs[:, cols_front].mean(1) - hs[:, cols_back].mean(1)
        terrain_pitch = -torch.atan2(delta_z, torch.tensor(half * res, device=hs.device))
        return terrain_pitch, hs.mean(1)

    def _phase4_terms(self) -> dict:
        """The task's own reward terms, unweighted. Computed in every run: the new reward uses them, the old
        reward only logs them (so conditions can be compared), and the runs below may add some of them."""
        d = self._robot.data
        legs_failed = ~self._per_leg_joint_status.bool().all(dim=2)                 # (N, 4)
        one_failed = legs_failed.sum(1) == 1
        terrain_pitch, ground = self._terrain_pitch_and_height()
        roll, pitch, _ = math_utils.euler_xyz_from_quat(d.root_quat_w)
        self.trunk_height = d.root_pos_w[:, 2] - ground
        imu_vel = d.root_link_lin_vel_w + torch.linalg.cross(
            d.root_link_ang_vel_w, math_utils.quat_apply(d.root_link_quat_w, self._imu_offset_b), dim=-1)
        acc = p4.load_acc_l2(imu_vel, self._imu_prev_vel, self.step_dt, self._imu_valid)
        if self._goal_eval:
            self._update_load_force()
        self._imu_prev_vel = imu_vel
        self._imu_valid[:] = 1.0
        self.load_acc = acc
        forces = self._contact_sensor.data.net_forces_w_history[:, :, self._thigh_contact_sensor_ids]
        self.thigh_contact = forces.norm(dim=-1).max(dim=1)[0] > 1.0
        forces = self._contact_sensor.data.net_forces_w_history[:, :, self._calf_contact_sensor_ids]
        self.calf_contact = forces.norm(dim=-1).max(dim=1)[0] > 1.0
        self._update_corridor_state()
        return {
            "track_ang_vel_z_strict": p4.track_ang_vel_z_strict(self._commands[:, 2], d.root_ang_vel_b[:, 2], one_failed),
            "corridor_offset": p4.corridor_offset(self.corridor_e, self._on_corridor.float()),
            "track_orientation_level": p4.track_orientation_level(roll, pitch, terrain_pitch),
            "load_acc_l2": acc,
            "belly_clearance": p4.belly_clearance(self.trunk_height),
            "failed_thigh_contact": p4.failed_thigh_contact(self.thigh_contact, legs_failed),
        }

    def _update_load_force(self):
        """Specific force (acceleration minus gravity) at the load point in the trunk frame, and trunk or
        hip contact. Goal evaluation only: the first step after a reset has no acceleration."""
        d = self._robot.data
        q = d.root_link_quat_w
        vel = d.root_link_lin_vel_w + torch.linalg.cross(
            d.root_link_ang_vel_w, math_utils.quat_apply(q, self._box_offset_b), dim=-1)
        acc = (vel - self._box_prev_vel) / self.step_dt * self._imu_valid.unsqueeze(-1)
        self._box_prev_vel = vel
        force = acc + torch.tensor([0.0, 0.0, GRAVITY], device=self.device)
        self.box_force_b = math_utils.quat_apply_inverse(q, force)
        ids = self._base_contact_sensor_id + self._hip_contact_sensor_ids
        self.trunk_contact = (self._contact_sensor.data.net_forces_w_history[:, :, ids].norm(dim=-1).max(dim=1)[0] > 1.0).any(-1)

    def _old_reward_changes(self, terms: dict) -> dict:
        """Goal task: what S2 and runs R1, R2, C1 add to the old reward (nothing with the default settings)."""
        # Each entry is added to the reward of this control step. Per-second weights are multiplied by dt, as
        # the base task's terms; the fall penalty is a one-off. The true fault is read here only, never by the policy.
        cfg, dt = self.cfg, self.step_dt
        changes = {}
        if cfg.old_reward_load_acc_weight != 0.0:
            changes["load_acc_l2"] = terms["load_acc_l2"] * cfg.old_reward_load_acc_weight * dt
        if not cfg.fault_tracking_gain:
            one_failed = (~self._per_leg_joint_status.bool().all(dim=2)).sum(1) == 1
            for name, weight in (("track_lin_vel_xy_exp", cfg.lin_vel_reward_scale),
                                 ("track_ang_vel_z_exp", cfg.yaw_rate_reward_scale)):
                value = getattr(custom_rewards, name)(self)
                changes[name] = (p4.without_fault_gain(value, one_failed) - value) * weight * dt
        if cfg.fall_penalty != 0.0:
            changes["fall_penalty"] = self.reset_terminated.float() * cfg.fall_penalty
        if cfg.dead_calf_contact_weight != 0.0:
            forces = self._contact_sensor.data.net_forces_w_history[:, :, self._feet_contact_sensor_ids]
            foot_contact = forces.norm(dim=-1).max(dim=1)[0] > 1.0
            calf_effectiveness = self.effectiveness[:, 8:12]                    # joint order is type major
            changes["dead_calf_contact"] = dt * cfg.dead_calf_contact_weight * p4.dead_calf_contact(
                foot_contact | self.calf_contact | self.thigh_contact, calf_effectiveness, cfg.fault_failed_threshold)
        return changes

    def _get_rewards(self) -> torch.Tensor:
        terms = self._phase4_terms()
        for k, v in terms.items():
            self._diag_sums[k] += v * self.step_dt
        # The value PPO learns from. Old reward: the base task's sum of terms (fault-aware, x1.5 tracking after a fault)
        # plus any run-specific changes. New reward: the base task's kept terms plus our replaced and new ones.
        if not self.cfg.new_reward:
            reward = super()._get_rewards()
            for k, v in self._old_reward_changes(terms).items():
                self._episode_sums[k] += v
                reward = reward + v
        else:
            dt = self.step_dt
            rewards = {name: getattr(custom_rewards, name)(self) * getattr(self.cfg, attr) * dt
                       for name, attr in p4.KEPT_BASE_TERMS.items()}
            for name, w in self.cfg.new_term_weights.items():
                rewards[name] = terms[name] * w * dt
            reward = torch.sum(torch.stack(list(rewards.values())), dim=0)
            bad = ~torch.isfinite(reward)
            if bad.any():
                print(f"[CorridorEnv] non-finite reward in {int(bad.sum())} envs, set to 0", flush=True)
                reward = torch.where(bad, torch.zeros_like(reward), reward)
            for key, value in rewards.items():
                self._episode_sums[key] += value
        # gate statistics: plain speed-tracking kernel (no fault multiplier); 0 after a fall comes from
        # the scheduled-length denominator in _record_episodes
        if self._curriculum is not None:
            d = self._robot.data
            kernel = torch.exp(-torch.sum(torch.square(self._commands[:, :2] - d.root_lin_vel_b[:, :2]), dim=1)
                               / TRACK_SIGMA2)
            alive = ~self.reset_terminated
            ran_with_fault = (self._time_since_reset - self.step_dt) >= self._fault.onset
            self._track_all_sum += kernel * alive
            self._track_post_sum += kernel * alive * ran_with_fault
            log = self._curriculum.step(int(self.common_step_counter // self.cfg.curriculum_steps_per_iteration))
            if log is not None:
                self._curriculum_log = log
                print("[curriculum] " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                                 for k, v in log.items()), flush=True)
        return reward

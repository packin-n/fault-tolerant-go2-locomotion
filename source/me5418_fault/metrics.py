"""Evaluation protocol and gait metrics (NumPy only, unit-tested locally in tests/test_metrics.py)."""
import numpy as np

# evaluation commands lie inside the base task's training range (vx, vy, yaw in +-0.3, +-0.25, +-0.3)
CMD_RANGE = ((0.1, 0.3), (-0.1, 0.1), (-0.2, 0.2))
ONSET_RANGE_S = (2.0, 5.0)          # leaves >= 1 s of healthy walking for the gait metrics
# Tracking score exp(-|v_xy - v_cmd|^2 / TRACK_SIGMA2), the base task's reward kernel. The MuJoCo pilot's
# 0.25 is far too lenient at these speeds: standing still under a 0.25 m/s command would score
# exp(-0.0625 / 0.25) = 0.78; with 0.05 it scores 0.29.
TRACK_SIGMA2 = 0.05


def episode_specs(per_joint, healthy, alphas, seed):
    """The fixed list of evaluation episodes, identical for every policy.

    `healthy` episodes without a fault, then `per_joint` episodes for each of the 12 actuators. Every faulty
    episode is repeated at each alpha in `alphas` with the SAME command and onset, so severities and policies
    are compared on paired episodes. Returns dicts {joint, onset, command, alpha, episode}; joint = -1 means healthy.
    """
    # Own random generator: the list depends on `seed` only (2024 in our runs).
    rng = np.random.default_rng(seed)
    # lo, hi: lower and upper limits of the command (vx, vy, yaw rate).
    lo, hi = np.array(CMD_RANGE).T
    base = []
    # Base episodes: first the healthy ones (joint -1), then per_joint episodes for each of the 12 joints.
    # Command and onset are drawn once per base episode.
    for joint in [-1] * healthy + [j for j in range(12) for _ in range(per_joint)]:
        # A random command inside the range, except for 10% stand-still (zero) commands.
        cmd = rng.uniform(lo, hi) if rng.random() >= 0.1 else np.zeros(3)
        base.append({"joint": joint, "onset": float(rng.uniform(*ONSET_RANGE_S)), "command": cmd.tolist()})
    # Expand each faulty base episode over the alphas (healthy ones keep alpha = 1).
    specs = []
    for i, b in enumerate(base):
        for alpha in ([1.0] if b["joint"] < 0 else alphas):
            specs.append({**b, "alpha": float(alpha), "episode": i})
    return specs


def gait_metrics(contact, foot_z, foot_v, sat, mask, dt, feet):
    """Gait quality of N episodes over a time window.

    contact/foot_z/foot_v: (T, N, 4) foot contact flag, foot height, foot speed; sat: (T, N) action saturated;
    mask: (T, N) steps inside the window; feet: (N, 4) feet to include (the faulty leg's foot can be left out).
    Returns per-episode arrays: step rate (min and max over feet), foot lift (min and mean), foot slip,
    share of saturated actions, window length.
    """
    steps = mask.sum(0).clip(min=1)                                            # (N,)
    m4 = mask[..., None] & feet[None]                                          # (T, N, 4)
    # A touchdown: in contact now, not in contact one step earlier, inside the window.
    touchdown = contact[1:] & ~contact[:-1] & m4[1:]                           # (T-1, N, 4)
    # Step rate = (touchdowns - 1) / time between first and last touchdown: unbiased for a periodic
    # gait even in a 1-2 s window (counting touchdowns per window undercounts by up to one).
    count = touchdown.sum(0)
    first = touchdown.argmax(0)
    last = touchdown.shape[0] - 1 - touchdown[::-1].argmax(0)
    span = np.maximum(last - first, 1) * dt
    td_hz = np.where(count >= 2, (count - 1) / span, count / (steps[:, None] * dt))   # (N, 4)
    # Foot lift = height range of the foot in the window, in cm (a dragged foot has about 0).
    z = np.where(m4, foot_z, np.nan)
    lift_cm = (np.nanmax(z, 0) - np.nanmin(z, 0)) * 100.0
    # Foot slip = mean foot speed while the foot is in contact (a planted foot should not slide).
    in_c = contact & m4
    slip = (foot_v * in_c).sum(0) / in_c.sum(0).clip(min=1)
    # Feet that are not evaluated (e.g. the faulty leg) become NaN and are ignored by the nan-aware
    # reductions below.
    nan_unused = lambda x: np.where(feet, x, np.nan)
    td_hz, lift_cm, slip = nan_unused(td_hz), nan_unused(lift_cm), nan_unused(slip)
    # Per episode: the worst and best foot step rate (min/max over feet), minimum and mean foot lift, mean
    # slip, share of saturated actions, window length in seconds.
    with np.errstate(all="ignore"):
        return {"td_hz_min": np.nanmin(td_hz, 1), "td_hz_max": np.nanmax(td_hz, 1),
                "lift_cm_min": np.nanmin(lift_cm, 1), "lift_cm_mean": np.nanmean(lift_cm, 1),
                "slip_mean": np.nanmean(slip, 1), "sat_frac": (sat & mask).sum(0) / steps,
                "window_s": mask.sum(0) * dt}


# ================================================================================================
# Corridor task: corridor task
# ================================================================================================
CORRIDOR_SPEED = 0.25              # m/s, test command
CORRIDOR_HALF_WIDTH = 0.40         # m
USABLE_MIN_HEIGHT = 0.20           # m, trunk height above the ground
USABLE_MAX_TILT = np.radians(20.0)
MISSION_MIN_Q = 0.8
# Corridor test loads (mass kg, dx m, dy m); x forward, y left
TEST_LOADS = {"L0": (0.0, 0.0, 0.0), "L1": (3.0, 0.0, 0.0), "L2": (6.0, 0.0, 0.0),
              "L3": (6.0, 0.06, 0.04), "L4": (6.0, -0.06, -0.04)}
STRESS_LOAD = (8.0, 0.0, 0.0)


def corridor_episode_specs(per_cell, healthy_per_load, alphas, seed, loads=TEST_LOADS, joints=range(12)):
    """Corridor test set: for each load, `healthy_per_load` healthy episodes and, for each joint,
    `per_cell` episodes, each repeated at every alpha (paired across alphas, loads and policies:
    the same onsets are used for every load). The command is the route controller's at 0.25 m/s."""
    rng = np.random.default_rng(seed)
    healthy_onsets = rng.uniform(*ONSET_RANGE_S, size=healthy_per_load)
    fault_onsets = rng.uniform(*ONSET_RANGE_S, size=(12, per_cell))
    specs, episode = [], 0
    for load_name, load in loads.items():
        for k in range(healthy_per_load):
            specs.append({"load": load_name, "payload": list(load), "joint": -1, "alpha": 1.0,
                          "onset": float(healthy_onsets[k]), "episode": episode})
            episode += 1
        for j in joints:
            for k in range(per_cell):
                for alpha in alphas:
                    specs.append({"load": load_name, "payload": list(load), "joint": j, "alpha": float(alpha),
                                  "onset": float(fault_onsets[j, k]), "episode": episode})
                episode += 1
    return specs


def corridor_progress(s, e, h, tilt, alive, onset_step, dt, v=CORRIDOR_SPEED, end_step=None):
    """Corridor progress score Q per episode.

    s, e, h, tilt: (T, N) position along / offset from the centre line, trunk height, total tilt (rad);
    alive: (T, N) True until the step of a fall (False from that step on; the evaluation records a
    window that ends before the time-out); onset_step: (N,) first step that runs with the fault.
    Step k's data is the state at t_k = (k + 1) dt; the fault onset is t0 = onset_step * dt.

    From t0 to the stop step (first step >= onset_step with a fall or |e| > 0.40 m), new ground
    n_k = max(0, s_k - m) beyond the furthest position so far m (m starts at s(t0)) is credited only in
    a usable posture (h >= 0.20 m and tilt <= 20 deg), and the credit never exceeds v (t_k - t0).
    Q = credit / (v (T - t0)), T the episode end. A fall or exit before t0 gives Q = 0.
    end_step (N,) optionally ends each episode's window earlier (T = end_step * dt), e.g. the first
    second after the fault.
    Returns a dict of (N,) arrays: q, fell (anywhere), exited (after t0), stop_s (time of the stop,
    nan without one), crawl_s (unusable time between t0 and the stop), pre_fault_fail.
    """
    T, N = s.shape
    end_step = np.full(N, T) if end_step is None else np.minimum(np.asarray(end_step), T)
    k = np.arange(T)[:, None]
    t = (k + 1) * dt
    t0 = onset_step * dt
    fell = ~alive.all(0)
    out_of_corridor = np.abs(e) > CORRIDOR_HALF_WIDTH
    pre = (k < onset_step[None]) & (~alive | out_of_corridor)
    pre_fail = pre.any(0)
    post = k >= onset_step[None]
    stop_ev = post & (~alive | out_of_corridor)
    stop_ev &= k < end_step[None]
    stop_step = np.where(stop_ev.any(0), stop_ev.argmax(0), T)
    exited = stop_ev.any(0) & alive[np.minimum(stop_step, T - 1), np.arange(N)] & (stop_step < T)
    usable = (h >= USABLE_MIN_HEIGHT) & (tilt <= USABLE_MAX_TILT)
    m = np.where(onset_step > 0, s[np.maximum(onset_step - 1, 0), np.arange(N)], 0.0)
    credit = np.zeros(N)
    crawl = np.zeros(N)
    for kk in range(T):
        active = (kk >= onset_step) & (kk < stop_step) & (kk < end_step)
        if not active.any():
            continue
        n_k = np.maximum(0.0, s[kk] - m)
        m = np.where(active, np.maximum(m, s[kk]), m)
        cap = v * (t[kk, 0] - t0)
        credit = np.where(active, np.minimum(credit + n_k * usable[kk], cap), credit)
        crawl += active & ~usable[kk]
    q = np.where(pre_fail, 0.0, credit / (v * np.maximum(end_step * dt - t0, dt)))
    return {"q": q, "fell": fell, "exited": exited, "pre_fault_fail": pre_fail,
            "stop_s": np.where(stop_step < T, (stop_step + 1) * dt - t0, np.nan), "crawl_s": crawl * dt}


def mission_success(q, fell, exited):
    """No fall, no corridor exit and at least 80 % of the scheduled distance."""
    return (~fell) & (~exited) & (q >= MISSION_MIN_Q)


def sign_reversals(x, mask, threshold=0.1):
    """(T, N) signal, (T, N) window -> (N,) number of sign reversals with hysteresis: the sign only
    counts once |x| > threshold (pilot check for left/right wobbling of the yaw rate)."""
    T, N = x.shape
    state = np.zeros(N)
    count = np.zeros(N, int)
    for k in range(T):
        s = np.where(mask[k] & (np.abs(x[k]) > threshold), np.sign(x[k]), 0.0)
        flip = (s != 0) & (state != 0) & (s != state)
        count += flip
        state = np.where(s != 0, s, state)
    return count


# exploratory run E1: rough test set
ROUGH_TEST_LOADS = {"L0": TEST_LOADS["L0"], "L2": TEST_LOADS["L2"]}


def rough_episode_specs(per_cell, healthy_per_cell, seed, groups, levels, loads=ROUGH_TEST_LOADS, joints=range(12)):
    """Rough test set: for each terrain group x level x load, `healthy_per_cell` healthy episodes and,
    for each joint, `per_cell` dead-motor episodes (alpha 0). Onsets are paired across groups, levels,
    loads and policies. The command is the route controller's at 0.25 m/s."""
    rng = np.random.default_rng(seed)
    healthy_onsets = rng.uniform(*ONSET_RANGE_S, size=healthy_per_cell)
    fault_onsets = rng.uniform(*ONSET_RANGE_S, size=(12, per_cell))
    specs, episode = [], 0
    for group in groups:
        for level in levels:
            for load_name, load in loads.items():
                cell = {"terrain": group, "level": int(level), "load": load_name, "payload": list(load)}
                for k in range(healthy_per_cell):
                    specs.append({**cell, "joint": -1, "alpha": 1.0, "onset": float(healthy_onsets[k]), "episode": episode})
                    episode += 1
                for j in joints:
                    for k in range(per_cell):
                        specs.append({**cell, "joint": j, "alpha": 0.0, "onset": float(fault_onsets[j, k]),
                                      "episode": episode})
                        episode += 1
    return specs


# ================================================================================================
# Goal task: per episode, did the robot reach the goal, did it fall while walking, and how did the scripted stop end
# ================================================================================================
GOAL_DISTANCE = 10.0               # m
GOAL_RADIUS = 0.30                 # m, arrival
GOAL_TIME_LIMIT_S = 80.0           # after the onset
GOAL_BEARINGS_DEG = (0.0, 45.0, -45.0, 90.0, -90.0, 180.0)   # relative to the heading, left positive
GOAL_LOADS_KG = (0.0, 5.0, 8.0)    # main tests, centred; stress 10 and 12 kg from the command line
GOAL_ALPHAS = (0.0, 0.05, 0.3, 0.6)
PATH_MARKS_M = (3.0, 5.0)
LIE_TOTAL_S = 5.0                  # zero command 1 s + fold 2 s + rest 1 s + final window 1 s
LIE_FINAL_WINDOW_S = 1.0
SAFE_TILT = np.radians(20.0)
SAFE_SPEED = 0.05                  # m/s, over the final window
SAFE_CONTACT_SPEED = 0.5           # m/s, trunk or hip at first contact
SAFE_MAX_HEIGHT = USABLE_MIN_HEIGHT   # m, final trunk height: below walking height, so the robot really lies down
LIE_FALL_TILT = np.radians(45.0)
AT_LIMIT = 0.99                    # share of the torque limit that counts as "at the limit"
GRAVITY = 9.81
FRICTION_MUS = (0.3, 0.5)          # reference only: an unsecured box


def goal_episode_specs(per_cell, healthy_per_cell, alphas, seed, loads_kg=GOAL_LOADS_KG, bearings_deg=GOAL_BEARINGS_DEG,
                       joints=range(12)):
    """Goal test set: for each centred load x bearing, `healthy_per_cell` healthy episodes and, for each
    joint, `per_cell` episodes, each repeated at every alpha (paired across alphas, loads and policies:
    same onsets for every load)."""
    rng = np.random.default_rng(seed)
    healthy_onsets = rng.uniform(*ONSET_RANGE_S, size=(len(bearings_deg), max(healthy_per_cell, 1)))
    fault_onsets = rng.uniform(*ONSET_RANGE_S, size=(12, len(bearings_deg), max(per_cell, 1)))
    specs, episode = [], 0
    for kg in loads_kg:
        cell = {"load": f"{kg:g}kg", "payload": [float(kg), 0.0, 0.0]}
        for b, bearing in enumerate(bearings_deg):
            for k in range(healthy_per_cell):
                specs.append({**cell, "bearing_deg": float(bearing), "joint": -1, "alpha": 1.0,
                              "onset": float(healthy_onsets[b, k]), "episode": episode})
                episode += 1
            for j in joints:
                for k in range(per_cell):
                    for alpha in alphas:
                        specs.append({**cell, "bearing_deg": float(bearing), "joint": j, "alpha": float(alpha),
                                      "onset": float(fault_onsets[j, b, k]), "episode": episode})
                    episode += 1
    return specs


def rough_goal_episode_specs(per_cell, healthy_per_cell, seed, groups, levels, loads_kg=GOAL_LOADS_KG,
                             bearings_deg=GOAL_BEARINGS_DEG, alphas=(0.0,)):
    """Goal set on rough ground: goal_episode_specs in each start tile (terrain group x level), at alpha 0
    unless `alphas` is given (onsets do not depend on `alphas`). Onsets are paired across tiles, loads,
    alphas and policies."""
    base = goal_episode_specs(per_cell, healthy_per_cell, tuple(alphas), seed, loads_kg, bearings_deg)
    cells = [(group, int(level)) for group in groups for level in levels]
    return [{**s, "terrain": group, "level": level, "episode": c * len(base) + s["episode"]}
            for c, (group, level) in enumerate(cells) for s in base]


def friction_ratio(force_b, mu):
    """|f_xy| / (mu f_z) of the specific force (..., 3) at the box centre in the trunk frame (+g along z
    when level and at rest); above 1 an unsecured box would slide. inf when it is not pressed on the back."""
    f_xy = np.hypot(force_b[..., 0], force_b[..., 1])
    f_z = force_b[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(f_z > 0, f_xy / (mu * f_z), np.inf)


class GoalRecorder:
    """Per-episode summaries of a goal evaluation, accumulated while the simulation runs (89 s x 3600
    robots do not fit in memory as full traces). update() takes one control step's state as NumPy arrays.

    Phases of an episode: before the goal appears, travelling (goal shown, reason == 0), stopped
    (reason > 0: lying down, or only standing without --lie-down). An episode is finished by a fall or
    LIE_TOTAL_S after it stopped; later steps are ignored. The walk window is the travelling phase.
    """

    def __init__(self, onset, fault_joint, torque_limits, dt, lie_enabled=True):
        self.onset = np.asarray(onset, dtype=float)
        self.joint = np.asarray(fault_joint)
        self.limits = np.asarray(torque_limits, dtype=float)
        self.dt, self.lie_enabled = dt, lie_enabled
        n = self.n = len(self.onset)
        self.rows = np.arange(n)
        self.faulty = self.joint >= 0
        self.leg = np.where(self.faulty, self.joint % 4, 0)
        self.working_motor = np.ones((n, 12), bool)
        self.working_motor[self.rows[self.faulty], self.joint[self.faulty]] = False
        self.working_foot = np.ones((n, 4), bool)
        self.working_foot[self.rows[self.faulty], self.leg[self.faulty]] = False
        z = lambda *shape: np.zeros((n,) + shape)
        nan = lambda: np.full(n, np.nan)
        self.done, self.fell, self.lie_done, self.contacted = (np.zeros(n, bool) for _ in range(4))
        self.fall_t, self.stop_t, self.stop_dist, self.first_contact_speed = nan(), nan(), nan(), nan()
        self.fall_phase = np.full(n, "", dtype=object)
        self.reason = np.zeros(n, int)
        self.path, self.n_walk, self.n_pre, self.pre_acc2 = z(), z(), z(), z()
        self.t_mark = {m: nan() for m in PATH_MARKS_M}
        self.tilt_mark = {m: nan() for m in PATH_MARKS_M}
        self.height_mark = {m: nan() for m in PATH_MARKS_M}
        self.tilt_sum, self.tilt_peak, self.tilt_over, self.height_sum, self.acc2_sum, self.force_peak = z(), z(), z(), z(), z(), z()
        self.friction_over = {mu: z() for mu in FRICTION_MUS}
        self.faulty_thigh, self.faulty_calf = z(), z()
        self.thigh_impulse, self.calf_impulse = z(), z()
        self.slip_sum, self.slip_n = z(4), z(4)
        self.tau2, self.tau_peak, self.tau_limit, self.energy = z(12), z(12), z(12), z()
        self.lie_force_peak, self.final_tilt, self.final_speed = z(), z(), z()
        self.final_height, self.final_dist = nan(), nan()
        self.prev_xy, self.prev_speed = None, np.zeros(n)

    def update(self, t, fell, goal_on, reason, lie_t0, dist, xy, tilt, height, speed, acc2, force_b, trunk_contact,
               thigh_f, calf_f, foot_contact, foot_speed, torque, power):
        """t: state time (s since reset); fell: this step ended the episode with a fall, so the other
        values already belong to the respawned robot and are not used for it."""
        dt = self.dt
        if self.prev_xy is None:
            self.prev_xy = xy.copy()
        step = np.linalg.norm(xy - self.prev_xy, axis=-1)
        fall = ~self.done & fell
        self.fell |= fall
        self.fall_t[fall] = t - self.onset[fall]
        self.fall_phase[fall & (self.reason > 0)] = "lying"
        self.fall_phase[fall & (self.reason == 0) & (self.path > 0)] = "walking"
        self.fall_phase[fall & (self.fall_phase == "")] = "before_goal"
        self.done |= fall
        live = ~self.done
        pre = live & ~goal_on & (t >= 1.0)
        walk = live & goal_on & (reason == 0)
        stopped = live & (reason > 0)
        self.n_pre += pre
        self.pre_acc2 += acc2 * pre
        # stop event
        new_stop = stopped & (self.reason == 0)
        self.reason[new_stop] = reason[new_stop]
        self.stop_t[new_stop] = lie_t0[new_stop] - self.onset[new_stop]
        self.stop_dist[new_stop] = dist[new_stop]
        # travelling
        self.n_walk += walk
        self.path += step * walk
        for m in PATH_MARKS_M:
            passed = walk & (self.path >= m) & np.isnan(self.t_mark[m])
            self.t_mark[m][passed] = t - self.onset[passed]
            self.tilt_mark[m][passed] = tilt[passed]
            self.height_mark[m][passed] = height[passed]
        self.tilt_sum += tilt * walk
        self.tilt_peak = np.where(walk, np.maximum(self.tilt_peak, tilt), self.tilt_peak)
        self.tilt_over += walk & (tilt > SAFE_TILT)
        self.height_sum += height * walk
        self.acc2_sum += acc2 * walk
        force = np.linalg.norm(force_b, axis=-1) / GRAVITY
        self.force_peak = np.where(walk, np.maximum(self.force_peak, force), self.force_peak)
        for mu in FRICTION_MUS:
            self.friction_over[mu] += walk & (friction_ratio(force_b, mu) > 1.0)
        leg_thigh, leg_calf = thigh_f[self.rows, self.leg] > 1.0, calf_f[self.rows, self.leg] > 1.0
        self.faulty_thigh += walk & self.faulty & leg_thigh
        self.faulty_calf += walk & self.faulty & leg_calf
        self.thigh_impulse += thigh_f.sum(-1) * dt * walk
        self.calf_impulse += calf_f.sum(-1) * dt * walk
        in_contact = foot_contact & walk[:, None]
        self.slip_sum += foot_speed * in_contact
        self.slip_n += in_contact
        tau = np.abs(torque)
        w12 = walk[:, None]
        self.tau2 += tau * tau * w12
        self.tau_peak = np.where(w12, np.maximum(self.tau_peak, tau), self.tau_peak)
        self.tau_limit += w12 & (tau >= AT_LIMIT * self.limits)
        self.energy += power * dt * walk
        # lie-down
        elapsed = t - lie_t0
        first = stopped & trunk_contact & ~self.contacted
        self.first_contact_speed[first] = self.prev_speed[first]
        self.contacted |= first
        self.lie_force_peak = np.where(stopped, np.maximum(self.lie_force_peak, force), self.lie_force_peak)
        final = stopped & (elapsed > LIE_TOTAL_S - LIE_FINAL_WINDOW_S)
        self.final_tilt = np.where(final, np.maximum(self.final_tilt, tilt), self.final_tilt)
        self.final_speed = np.where(final, np.maximum(self.final_speed, speed), self.final_speed)
        self.final_height = np.where(stopped, height, self.final_height)
        self.final_dist = np.where(live, dist, self.final_dist)
        finished = stopped & (elapsed >= LIE_TOTAL_S)
        self.lie_done |= finished
        self.done |= finished
        self.prev_xy = xy.copy()
        self.prev_speed = speed.copy()

    def all_done(self):
        return bool(self.done.all())

    def safe_lying(self):
        contact_ok = np.isnan(self.first_contact_speed) | (self.first_contact_speed <= SAFE_CONTACT_SPEED)
        return (self.lie_enabled & self.lie_done & ~self.fell & (self.final_tilt <= SAFE_TILT)
                & (self.final_speed < SAFE_SPEED) & (self.final_height <= SAFE_MAX_HEIGHT) & contact_ok)

    def episodes(self):
        """Dict of (N,) arrays, one entry per episodes.csv column. nan: does not apply."""
        walk_n = np.maximum(self.n_walk, 1)
        arrived = self.reason == 1
        safe = self.safe_lying()
        progress = GOAL_DISTANCE - self.final_dist
        limits = np.where(self.working_motor, self.limits, np.nan)
        masked = lambda x: np.where(self.working_motor, x, np.nan)
        rms = masked(np.sqrt(self.tau2 / walk_n[:, None])) / limits
        peak = masked(self.tau_peak) / limits
        at_limit = masked(self.tau_limit) / walk_n[:, None]
        slip_w = (self.slip_sum * self.working_foot).sum(1) / np.maximum((self.slip_n * self.working_foot).sum(1), 1)
        slip_f = np.where(self.faulty, self.slip_sum[self.rows, self.leg] / np.maximum(self.slip_n[self.rows, self.leg], 1), np.nan)
        has_walk = self.n_walk > 0
        walked = self.path > 0.05
        over = lambda x: np.where(has_walk, x / walk_n, np.nan)
        out = {
            "fell": self.fell.astype(int), "fall_phase": self.fall_phase,
            "fall_after_onset_s": self.fall_t, "arrived": arrived.astype(int), "safe_lying": safe.astype(int),
            "stop_reason": self.reason, "stop_after_onset_s": self.stop_t,
            "arrival_s": np.where(arrived, self.stop_t, np.nan), "final_dist_m": self.final_dist,
            "path_m": self.path, "path_efficiency": np.where(walked, np.clip(progress, 0.0, None) / np.maximum(self.path, 1e-6), np.nan),
            "walk_s": self.n_walk * self.dt,
            "first_contact_speed": self.first_contact_speed, "final_tilt_deg": np.degrees(self.final_tilt),
            "final_speed": self.final_speed, "final_height": self.final_height, "lie_peak_g": self.lie_force_peak,
            "tilt_mean_deg": over(np.degrees(self.tilt_sum)), "tilt_peak_deg": np.where(has_walk, np.degrees(self.tilt_peak), np.nan),
            "tilt_over20_frac": over(self.tilt_over), "height_mean": over(self.height_sum),
            "load_acc2_mean": over(self.acc2_sum), "pre_load_acc2_mean": self.pre_acc2 / np.maximum(self.n_pre, 1),
            "load_peak_g": np.where(has_walk, self.force_peak, np.nan),
            "faulty_thigh_frac": np.where(self.faulty, over(self.faulty_thigh), np.nan),
            "faulty_calf_frac": np.where(self.faulty, over(self.faulty_calf), np.nan),
            "thigh_impulse_Ns": self.thigh_impulse, "calf_impulse_Ns": self.calf_impulse,
            "slip_working": np.where(has_walk, slip_w, np.nan), "slip_faulty": slip_f,
            "motor_rms_mean": np.where(has_walk, np.nanmean(rms, 1), np.nan), "motor_rms_max": np.where(has_walk, np.nanmax(rms, 1), np.nan),
            "motor_peak_max": np.where(has_walk, np.nanmax(peak, 1), np.nan),
            "motor_at_limit_mean": np.where(has_walk, np.nanmean(at_limit, 1), np.nan),
            "motor_at_limit_max": np.where(has_walk, np.nanmax(at_limit, 1), np.nan),
            "energy_per_m": np.where(walked, self.energy / np.maximum(self.path, 1e-6), np.nan),
        }
        for mu in FRICTION_MUS:
            out[f"slide_mu{mu:g}_frac"] = over(self.friction_over[mu])
        for m in PATH_MARKS_M:
            out[f"t_{m:g}m"] = self.t_mark[m]
            out[f"tilt_{m:g}m_deg"] = np.degrees(self.tilt_mark[m])
            out[f"height_{m:g}m"] = self.height_mark[m]
        return out


def goal_summary_text(rows, label, seconds=None):
    """Text summary of a goal evaluation from its per-episode rows (dicts as written to episodes.csv, values may be
    strings). Main measures: arrived (reached the 0.30 m radius) and fell walking (trunk or hip contact, or tipping,
    before the stop). Fell lying (a fall in the scripted stop that follows) is listed separately for completeness."""
    num = lambda v: float(v) if v not in ("", None) else float("nan")
    mean = lambda xs: float(np.nanmean(xs)) if len(xs) and not np.all(np.isnan(xs)) else float("nan")
    def line(rs):
        arr = mean([num(r["arrived"]) for r in rs])
        fw = mean([float(r["fall_phase"] == "walking") for r in rs])
        fl = mean([float(r["fall_phase"] == "lying") for r in rs])
        t = mean([num(r["arrival_s"]) for r in rs])
        dist = mean([num(r["final_dist_m"]) for r in rs])
        return f"arrived {arr:.2f}  fell walking {fw:.2f}  fell lying {fl:.2f} | arrival time {t:.1f} s, final distance {dist:.2f} m"
    head = f"policy: {label} ({len(rows)} episodes" + (f", simulated {seconds:.0f} s)" if seconds else ")")
    lines = [head]
    healthy = [r for r in rows if r["joint"] == "none"]
    if healthy:
        lines.append(f"healthy ({len(healthy)} ep): {line(healthy)}")
        for load in dict.fromkeys(r["load"] for r in healthy):
            lines.append(f"    {load:<5}: {line([r for r in healthy if r['load'] == load])}")
    faulty = [r for r in rows if r["joint"] != "none"]
    for a in sorted({num(r["alpha"]) for r in faulty}):
        rs = [r for r in faulty if num(r["alpha"]) == a]
        lines.append(f"alpha={a:g} ({len(rs)} ep): {line(rs)}")
        for key, values in (("jtype", ("hip", "thigh", "calf")), ("load", tuple(dict.fromkeys(r["load"] for r in rs)))):
            for val in values:
                sub = [r for r in rs if r[key] == val]
                if sub:
                    lines.append(f"    {val:<5}: {line(sub)}")
    return "\n".join(lines)

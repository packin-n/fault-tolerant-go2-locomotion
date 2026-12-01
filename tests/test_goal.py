"""Local tests for the Goal task:  python tests/test_goal.py

Plain asserts (no pytest dependency); also collected by pytest if it is installed."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from me5418_fault.metrics import (  # noqa: E402
    GOAL_BEARINGS_DEG, GOAL_DISTANCE, GOAL_RADIUS, LIE_TOTAL_S, GoalRecorder, friction_ratio, goal_episode_specs,
    rough_goal_episode_specs,
)
from me5418_fault.rewards import STAGE2_ENERGY_WEIGHT, STAGE2_LOAD_ACC_WEIGHT  # noqa: E402
from me5418_fault.route import (  # noqa: E402
    LIE_ARRIVED, LIE_NO_PROGRESS, LIE_NONE, LIE_POSE, LIE_TILT, LIE_TIME_LIMIT, AbortRule, GoalController, LieDownScript,
    RiskSlowdown, goal_polar, goal_position, lying_done,
)

DEFAULT_POSE = [0.0] * 4 + [0.9] * 4 + [-1.8] * 4
LIMITS = np.array([23.7] * 8 + [45.43] * 4)


def test_friction_ratio_static_tilt():
    """A box on a back tilted by atan(mu) is at the sliding limit: 16.7 deg at 0.3, 26.6 deg at 0.5."""
    for mu, deg in ((0.3, 16.7), (0.5, 26.6)):
        for d, above in ((deg - 0.1, False), (deg + 0.1, True)):
            th = math.radians(d)
            f = np.array([9.81 * math.sin(th), 0.0, 9.81 * math.cos(th)])
            assert (friction_ratio(f, mu) > 1.0) == above
    assert friction_ratio(np.array([0.0, 1.0, 0.0]), 0.3) == np.inf      # not pressed on the back
    assert friction_ratio(np.array([0.0, 0.0, 9.81]), 0.3) == 0.0


def test_goal_position_and_polar():
    pos, yaw = torch.tensor([[1.0, 2.0]]), torch.tensor([math.pi / 2])
    goal = goal_position(pos, yaw, torch.tensor([math.pi / 2]), 10.0)    # 90 deg left of heading +y: world -x
    assert torch.allclose(goal, torch.tensor([[-9.0, 2.0]]), atol=1e-4)
    dist, err = goal_polar(pos, yaw, goal)
    assert math.isclose(dist.item(), 10.0, abs_tol=1e-4) and math.isclose(err.item(), math.pi / 2, abs_tol=1e-5)


def test_controller_speed_and_limits():
    c = GoalController()
    cmd = c.command(torch.tensor([0.0, 0.1, -0.1, math.pi / 2, math.pi]))
    assert torch.all(cmd[:, 1] == 0)
    assert math.isclose(cmd[0, 0].item(), 0.25, abs_tol=1e-6) and cmd[0, 2] == 0
    assert cmd[1, 2] > 0 and cmd[2, 2] < 0                               # goal left: turn left
    assert math.isclose(cmd[3, 0].item(), 0.10, abs_tol=1e-6)            # abeam
    assert math.isclose(cmd[4, 0].item(), 0.10, abs_tol=1e-6)            # behind: never below min_speed
    assert math.isclose(cmd[4, 2].item(), 0.3, abs_tol=1e-6) or math.isclose(cmd[4, 2].item(), -0.3, abs_tol=1e-6)


def test_closed_loop_reaches_the_goal_from_every_bearing():
    """Unicycle that tracks the command perfectly arrives in about the expected time and does not circle."""
    c, dt = GoalController(), 0.02
    for deg in GOAL_BEARINGS_DEG:
        x, yaw = torch.zeros(1, 2), torch.zeros(1)
        goal = goal_position(x, yaw, torch.tensor([math.radians(deg)]), GOAL_DISTANCE)
        arrived_at = None
        for k in range(int(80 / dt)):
            dist, err = goal_polar(x, yaw, goal)
            if dist.item() <= GOAL_RADIUS:
                arrived_at = k * dt
                break
            cmd = c.command(err)
            x = x + cmd[:, 0] * dt * torch.stack((torch.cos(yaw), torch.sin(yaw)), -1)
            yaw = yaw + cmd[:, 2] * dt
        assert arrived_at is not None, deg
        assert arrived_at < (GOAL_DISTANCE / 0.25) + 15, (deg, arrived_at)


def test_slowdown():
    s = RiskSlowdown()
    cap = s.cap(torch.tensor([0.0, 0.5, 0.0, 0.26]), torch.tensor([0.0, 0.0, 6.0, 0.0]))
    assert math.isclose(cap[0].item(), 0.25, abs_tol=1e-6)
    assert math.isclose(cap[1].item(), 0.15, abs_tol=1e-6) and math.isclose(cap[2].item(), 0.15, abs_tol=1e-6)
    assert 0.15 < cap[3].item() < 0.25


def test_abort_rule():
    dt = 0.02
    rule = AbortRule(4, dt, "cpu")
    # 0 walks well; 1 tilted; 2 stuck; 3 no longer travelling (never aborts)
    d = torch.tensor([10.0, 10.0, 10.0, 10.0])
    reasons = []
    travelling = torch.tensor([True, True, True, False])
    for k in range(int(16 / dt)):
        t = torch.full((4,), k * dt)
        d = d - torch.tensor([0.25, 0.25, 0.0, 0.0]) * dt
        tilt = torch.tensor([0.1, 0.4 if k * dt > 2.0 else 0.1, 0.1, 0.9])
        reasons.append(rule.update(travelling, t, d, tilt))
    r = torch.stack(reasons)
    assert (r[:, 0] == LIE_NONE).all() and (r[:, 3] == LIE_NONE).all()
    first_tilt = (r[:, 1] == LIE_TILT).float().argmax().item() * dt
    assert 2.4 < first_tilt < 2.6
    first_stuck = (r[:, 2] == LIE_NO_PROGRESS).float().argmax().item() * dt
    assert 14.9 < first_stuck < 15.1
    # a 180 deg turn at 0.3 rad/s (10.5 s without progress) then 0.25 m/s: 0.075 m/s over 15 s, no abort
    rule = AbortRule(1, dt, "cpu")
    d = torch.tensor([10.0])
    for k in range(int(30 / dt)):
        t = k * dt
        d = d - (0.25 * dt if t > 10.5 else 0.0)
        assert rule.update(torch.tensor([True]), torch.tensor([t]), d, torch.tensor([0.0])) == LIE_NONE
    # distances from before the goal appeared are never compared (they mean nothing), whatever the clock says
    rule = AbortRule(1, dt, "cpu")
    for k in range(100):
        rule.update(torch.tensor([False]), torch.tensor([-1.0]), torch.tensor([0.0]), torch.tensor([0.0]))
    d = 10.0
    for k in range(int(20 / dt)):
        d -= 0.25 * dt
        t = 0.0199 + k * dt
        assert rule.update(torch.tensor([True]), torch.tensor([t]), torch.tensor([d]), torch.tensor([0.0])) == LIE_NONE
    # time limit
    rule = AbortRule(1, dt, "cpu", window_s=1.0, min_progress=0.0)
    r = rule.update(torch.tensor([True]), torch.tensor([80.1]), torch.tensor([-100.0]), torch.tensor([0.0]))
    assert r == LIE_TIME_LIMIT


def test_lie_down_script_and_pose():
    s = LieDownScript()
    b = s.blend(torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0]))
    assert b[0] == 0 and b[1] == 0 and math.isclose(b[2].item(), 0.5, abs_tol=1e-6) and b[3] == 1 and b[4] == 1
    assert s.settle_s + s.fold_s < LIE_TOTAL_S
    for q, d in zip(LIE_POSE, DEFAULT_POSE):
        assert abs(q - d) <= 1.5                                        # inside the action clip
    # Go2 joint limits (mujoco_menagerie go2.xml): thigh -0.52 (rear) .. 3.49 (front), calf -2.72 .. -0.84
    assert all(-1.04 <= q <= 1.04 for q in LIE_POSE[:4])
    assert all(-0.52 <= q <= 3.49 for q in LIE_POSE[4:8])
    assert all(-2.72 <= q <= -0.84 for q in LIE_POSE[8:])


def test_lie_down_rear_first():
    t = torch.tensor([0.0, 1.0, 1.6, 1.8, 2.2, 2.4, 3.0, 4.0])
    same = LieDownScript().joint_blend(t)
    assert same.shape == (8, 12) and torch.equal(same, LieDownScript().blend(t).unsqueeze(-1).expand(-1, 12))
    w = LieDownScript(rear_first=True).joint_blend(t)
    front, rear = w[:, [0, 1, 4, 5, 8, 9]], w[:, [2, 3, 6, 7, 10, 11]]
    assert (front == front[:, :1]).all() and (rear == rear[:, :1]).all()
    assert (w[:2] == 0).all() and (w[6:] == 1).all()                    # same start and end as the default
    assert front[3, 0] == 0 and rear[4, 0] == 1                         # front starts at 1.8 s, rear done at 2.2 s
    assert math.isclose(rear[2, 0].item(), 0.5, abs_tol=1e-6) and math.isclose(front[5, 0].item(), 0.5, abs_tol=1e-6)
    assert (rear >= front).all()


def test_lying_termination():
    died = torch.tensor([True, True, False, False])
    lying = torch.tensor([True, True, False, True])
    tilt = torch.tensor([0.3, 1.0, 1.0, 0.3])
    assert lying_done(died, lying, tilt).tolist() == [False, True, False, False]   # contact while lying is no fall


def test_stage2_reward_signs():
    assert STAGE2_LOAD_ACC_WEIGHT < 0 and STAGE2_ENERGY_WEIGHT < -1e-4


def test_rough_goal_specs():
    groups, levels = ["bumps", "stairs_up"], (2, 4)
    specs = rough_goal_episode_specs(1, 1, 2024, groups, levels)
    assert len(specs) == 2 * 2 * 3 * 6 * (1 + 12)
    assert len({s["episode"] for s in specs}) == len(specs)
    assert all(s["alpha"] == 0.0 for s in specs if s["joint"] >= 0)
    # paired: the same onsets in every start tile
    cells = {}
    for s in specs:
        cells.setdefault((s["terrain"], s["level"]), []).append((s["load"], s["bearing_deg"], s["joint"], round(s["onset"], 9)))
    assert len(cells) == 4 and len({tuple(v) for v in cells.values()}) == 1
    # partial faults: same episodes and onsets as alpha 0, only alpha changes
    partial = rough_goal_episode_specs(1, 1, 2024, groups, levels, alphas=(0.3,))
    assert [(s["episode"], s["joint"], s["onset"], s["terrain"]) for s in partial] == \
        [(s["episode"], s["joint"], s["onset"], s["terrain"]) for s in specs]
    assert all(s["alpha"] == 0.3 for s in partial if s["joint"] >= 0)


def test_specs_size_and_pairing():
    specs = goal_episode_specs(4, 8, (0.0, 0.05, 0.3, 0.6), 2024)
    assert len(specs) == 3600
    assert sum(s["joint"] >= 0 for s in specs) == 3456 and sum(s["joint"] < 0 for s in specs) == 144
    stress = goal_episode_specs(4, 0, (0.0,), 2024, loads_kg=(10.0, 12.0))
    assert len(stress) == 576
    key = lambda s: (s["joint"], s["bearing_deg"])
    onsets = {}
    for s in specs:
        if s["joint"] >= 0:
            onsets.setdefault((s["episode"], s["alpha"]), s["onset"])
    by_ep = {}
    for s in specs:
        by_ep.setdefault(s["episode"], set()).add(s["onset"])
    assert all(len(v) == 1 for v in by_ep.values())                     # same onset at every alpha
    a = [s["onset"] for s in specs if s["load"] == "0kg" and s["joint"] == 3 and s["bearing_deg"] == 90 and s["alpha"] == 0]
    b = [s["onset"] for s in specs if s["load"] == "8kg" and s["joint"] == 3 and s["bearing_deg"] == 90 and s["alpha"] == 0]
    assert a == b and len(a) == 4                                       # and at every load
    assert key(specs[0]) == (-1, 0.0)


def fake_step(rec, t, **over):
    n = rec.n
    a = dict(fell=np.zeros(n, bool), goal_on=np.ones(n, bool), reason=np.zeros(n, int), lie_t0=np.full(n, np.inf),
             dist=np.full(n, 5.0), xy=np.zeros((n, 2)), tilt=np.zeros(n), height=np.full(n, 0.3), speed=np.full(n, 0.25),
             acc2=np.full(n, 4.0), force_b=np.tile([0.0, 0.0, 9.81], (n, 1)), trunk_contact=np.zeros(n, bool),
             thigh_f=np.zeros((n, 4)), calf_f=np.zeros((n, 4)), foot_contact=np.ones((n, 4), bool),
             foot_speed=np.full((n, 4), 0.1), torque=np.zeros((n, 12)), power=np.full(n, 10.0))
    a.update(over)
    rec.update(t, **a)


def test_recorder_results_and_risks():
    dt = 0.02
    # 0 arrives and lies safely, 1 aborts and lies safely, 2 falls while walking, 3 lies with a hard landing
    rec = GoalRecorder([1.0] * 4, [-1, 4, 8, 0], LIMITS, dt)
    t, x = 1.0, 0.0
    for k in range(100):                                                # 2 s travelling at 0.25 m/s
        t += dt
        x += 0.25 * dt
        fell = np.array([False, False, k == 50, False])
        torque = np.zeros((4, 12))
        torque[:, 8] = 45.43
        torque[1, 4] = 100.0                                            # the faulty motor of robot 1 is ignored
        thigh = np.zeros((4, 4))
        thigh[1, 0] = 10.0                                              # faulty leg FL thigh of robot 1
        fake_step(rec, t, xy=np.tile([x, 0.0], (4, 1)), fell=fell, torque=torque, thigh_f=thigh)
    assert rec.fell.tolist() == [False, False, True, False]
    t_stop = t
    reason = np.array([LIE_ARRIVED, LIE_TILT, 0, LIE_NO_PROGRESS])
    for k in range(int(LIE_TOTAL_S / dt) + 1):
        t += dt
        contact = np.array([k == 100, k == 100, False, k == 100])
        speed = np.where(k * dt > 2.9, 0.01, 0.3) * np.ones(4)
        speed[3] = 0.9 if k == 99 else speed[3]
        tilt = np.array([0.1, 0.2, 0.0, 0.1])
        fake_step(rec, t, reason=reason, lie_t0=np.full(4, t_stop), dist=np.array([0.2, 4.0, 5.0, 3.0]),
                  trunk_contact=contact, speed=speed, tilt=tilt, height=np.full(4, 0.1))
    assert rec.all_done()
    ep = rec.episodes()
    assert ep["fell"].tolist() == [0, 0, 1, 0]
    assert ep["safe_lying"][[0, 1, 3]].tolist() == [1, 1, 0]
    assert ep["arrived"].tolist() == [1, 0, 0, 0]
    assert math.isclose(ep["path_m"][0], 99 * 0.25 * dt, abs_tol=1e-6)
    assert ep["fall_phase"].tolist()[2] == "walking"
    assert math.isclose(ep["arrival_s"][0], 2.0, abs_tol=1e-6)
    assert math.isclose(ep["first_contact_speed"][3], 0.9, abs_tol=1e-6)
    assert math.isclose(ep["faulty_thigh_frac"][1], 1.0, abs_tol=1e-6)
    assert math.isclose(ep["motor_peak_max"][0], 1.0, abs_tol=1e-6)     # the calf at its limit
    assert math.isclose(ep["motor_peak_max"][1], 1.0, abs_tol=1e-6)     # 100 Nm on the faulty motor ignored
    assert ep["motor_at_limit_max"][0] == 1.0
    assert math.isclose(ep["energy_per_m"][0], 40.0, rel_tol=0.02)      # 10 W at 0.25 m/s
    assert math.isclose(ep["load_peak_g"][0], 1.0, abs_tol=1e-6)


def test_recorder_after_fall_ignores_the_respawned_robot():
    rec = GoalRecorder([1.0], [0], LIMITS, 0.02)
    fake_step(rec, 2.0, tilt=np.array([0.1]))
    fake_step(rec, 2.02, fell=np.array([True]), tilt=np.array([1.5]), xy=np.array([[100.0, 0.0]]))
    fake_step(rec, 2.04, goal_on=np.array([False]), tilt=np.array([1.5]))
    ep = rec.episodes()
    assert math.isclose(ep["tilt_peak_deg"][0], math.degrees(0.1), abs_tol=1e-6)
    assert ep["path_m"][0] == 0.0 and ep["fell"][0] == 1


def test_standing_still_is_not_lying():
    """Calm and level at walking height, with no trunk contact: not a safe lying position."""
    dt = 0.02
    rec = GoalRecorder([1.0] * 2, [-1, -1], LIMITS, dt)
    t, t_stop = 1.0, 1.0
    for k in range(int(LIE_TOTAL_S / dt) + 2):
        t += dt
        fake_step(rec, t, reason=np.array([LIE_ARRIVED, LIE_ARRIVED]), lie_t0=np.full(2, t_stop), speed=np.zeros(2),
                  tilt=np.zeros(2), dist=np.array([0.2, 0.2]), height=np.array([0.10, 0.30]))
    assert rec.all_done()
    assert rec.episodes()["safe_lying"].tolist() == [1, 0]


def test_no_lie_down_gives_no_safe_lying():
    rec = GoalRecorder([1.0], [-1], LIMITS, 0.02, lie_enabled=False)
    t = 2.0
    for _ in range(int(LIE_TOTAL_S / 0.02) + 1):
        t += 0.02
        fake_step(rec, t, reason=np.array([LIE_ARRIVED]), lie_t0=np.array([2.0]), speed=np.array([0.0]))
    assert rec.all_done() and rec.episodes()["safe_lying"][0] == 0 and rec.episodes()["fell"][0] == 0


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} tests passed")

"""Task configurations: the base task's flat Go2 configuration, changed to the proposal's hidden-fault question.

Kept from the base task (`Go2FlatEnvCfg`): robot model, PACE actuators, physics, reward recipe and
weights, domain randomization (friction, mass, COM, joint friction/armature, PD gains, pushes),
action noise, command sampler, termination.

Changed:
* observation: the proposal's 45-D frame (no base linear velocity, no joint status, no expert id),
  per-frame sensor noise, stacked over `history_length` frames;
* faults: one actuator, partial severity alpha, mid-episode onset, hidden from the policy
  (privileged critic only), instead of the base task's whole-leg alpha = 0 faults from the reset;
* oracle variant: the true 12-D effectiveness appended to the policy observation.
"""
from __future__ import annotations

import isaaclab.envs.mdp as mdp
from .base.go2_env_cfg import EventCfg, Go2FlatEnvCfg, Go2RoughBlindEnvCfg, Go2RoughVisionEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg
from isaaclab.utils import configclass

from .actuators import GO2_FAULTY_CFG
from .fault_model import FRAME_DIM, FRAME_NOISE_STD, NUM_JOINTS
from .payload import PAYLOAD_DIM, PayloadDistribution, set_trunk_payload
from .rewards import (
    NEW_TERM_WEIGHTS, R1_FALL_PENALTY, R2_DEAD_CALF_CONTACT_WEIGHT, STAGE2_ENERGY_WEIGHT, STAGE2_LOAD_ACC_WEIGHT,
)
from .terrain import TEACHER_EXTRA_DIM, scan_num_rays

# custom_observations._get_privileged_observation: PD gains 12 + 12, height error 1, terrain
# pitch 1, foot contacts 4, air time 4, contact time 4.
BASE_PRIVILEGED_DIM = 38
# added to the critic: true effectiveness (12) and base linear velocity (3)
EXTRA_CRITIC_DIM = NUM_JOINTS + 3


@configclass
class HiddenFaultGo2FlatEnvCfg(Go2FlatEnvCfg):
    robot = GO2_FAULTY_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # --- observation -------------------------------------------------------------------------
    history_length: int = 1          # H stacked frames (Policy 3 uses 2, 4, 8)
    oracle: bool = False             # Policy 4: append the true effectiveness
    frame_noise_std: list = FRAME_NOISE_STD
    frame_noise_level: float = 1.0   # multiplies frame_noise_std (0 = noise-free ablation)
    use_concurrent_state_est = False
    use_rma = False
    use_clock_signal = False
    use_imu = False
    use_asymmetric_ppo = True
    # Noise is added per frame before stacking (env.py). The base task's env-level model would re-noise
    # the whole stacked vector every step, so the same past frame would differ between steps.
    observation_noise_model = None

    # --- faults ------------------------------------------------------------------------------
    fault_prob: float = 0.85
    fault_severe_prob: float = 0.5
    fault_severe_max: float = 0.2
    fault_onset_range_s: tuple = (0.0, 10.0)
    # A joint below this effectiveness counts as "failed" for the base task's fault-aware reward and
    # termination terms (e.g. no air-time demand on a dead leg). Reward only, never observed.
    fault_failed_threshold: float = 0.3
    # The base task's own failure sampler is reduced to its no-failure case; ours replaces it.
    failure_type_activation = [1] + [0] * 29

    def __post_init__(self):
        """Derive the network input sizes from history_length and oracle."""
        # Run the base class's own post-initialisation first, if it has one.
        parent = getattr(super(), "__post_init__", None)
        if parent is not None:
            parent()
        if self.history_length < 1:
            raise ValueError("history_length must be >= 1")
        # Tell the base task that the observation contains history.
        self.use_observation_history = self.history_length > 1
        # Input sizes. Actor: 45 * H (+12 for the oracle) = 45 / 90 / 180 / 360 / 57. Critic: actor input
        # + 38 privileged + 15 extra.
        self.single_observation_space = FRAME_DIM
        self.observation_space = FRAME_DIM * self.history_length + (NUM_JOINTS if self.oracle else 0)
        self.state_space = self.observation_space + BASE_PRIVILEGED_DIM + EXTRA_CRITIC_DIM


# --- the proposal's policy variants (identical except for the fields below) --------------------
@configclass
class P1NominalEnvCfg(HiddenFaultGo2FlatEnvCfg):
    """Policy 1: trained without faults."""
    fault_prob: float = 0.0


@configclass
class P2MemorylessEnvCfg(HiddenFaultGo2FlatEnvCfg):
    """Policy 2: fault-randomized, current frame only (H = 1)."""


@configclass
class P3H2EnvCfg(HiddenFaultGo2FlatEnvCfg):
    history_length: int = 2


@configclass
class P3H4EnvCfg(HiddenFaultGo2FlatEnvCfg):
    history_length: int = 4


@configclass
class P3H8EnvCfg(HiddenFaultGo2FlatEnvCfg):
    history_length: int = 8


@configclass
class P4OracleEnvCfg(HiddenFaultGo2FlatEnvCfg):
    """Policy 4 (reference only): current frame plus the true effectiveness."""
    oracle: bool = True


VARIANTS = {
    "P1-Nominal": P1NominalEnvCfg,
    "P2-H1": P2MemorylessEnvCfg,
    "P3-H2": P3H2EnvCfg,
    "P3-H4": P3H4EnvCfg,
    "P3-H8": P3H8EnvCfg,
    "P4-Oracle": P4OracleEnvCfg,
}


# ================================================================================================
# Load-carrying corridor task. The classes above stay unchanged.
# ================================================================================================
@configclass
class CorridorEventCfg(EventCfg):
    """Base-task randomization with the trunk mass and CoM events replaced by the payload.

    The base task's base_com (+-3 cm, accumulating), add_base_mass (+U(-5, 5) kg, overwritten anyway) and
    scale_all_link_masses (x U(0.9, 1.1) on every body, trunk included) are removed. The legs keep
    their +-10 % scaling; the trunk is default trunk + box (payload.py). The leg event only touches
    the bodies it names, so the order of the two startup events does not matter.
    """
    base_com = None
    add_base_mass = None
    scale_all_link_masses = None
    scale_leg_masses = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="^(?!base$).*"), "mass_distribution_params": (0.9, 1.1),
                "operation": "scale"},
    )
    trunk_payload = EventTerm(func=set_trunk_payload, mode="startup", params={"dist": PayloadDistribution()})


# added to the corridor-task critic in every condition: load (mass, dx, dy) and corridor offset + heading error
CORRIDOR_EXTRA_CRITIC_DIM = PAYLOAD_DIM + 2


@configclass
class CorridorGo2EnvCfg(HiddenFaultGo2FlatEnvCfg):
    """Corridor task: carry an unknown 0-6 kg load along a 0.8 m corridor after a hidden fault (H = 1).

    Same as the flat-walking P2-H1 (45-D frame, fault model and distribution, PPO settings) except:
    * load: CorridorEventCfg (payload.py), drawn once per robot;
    * commands: 80 % of episodes follow the corridor through the fixed route controller (route.py) at
      a speed ~ U(0.1, 0.3) m/s; 20 % keep the base task's random command schedule;
    * critic: + load and corridor state in every condition; oracle policy: + effectiveness and load;
    * reward: the base task's (old) or the redesigned reward (rewards.py; `new_reward`);
    * faults: optional mild-to-severe alpha curriculum (fault_model.FaultCurriculum; `curriculum`).
    """
    events: CorridorEventCfg = CorridorEventCfg()

    random_command_prob: float = 0.2
    corridor_speed_range: tuple = (0.1, 0.3)
    route_lookahead: float = 1.0
    route_k_heading: float = 2.0
    route_max_yaw_rate: float = 0.3

    new_reward: bool = False
    new_term_weights: dict = dict(NEW_TERM_WEIGHTS)
    new_ang_vel_xy_scale: float = -0.5       # base-task track_ang_vel_xy_l2 weight in the new reward (-0.25 old)
    old_reward_load_acc_weight: float = 0.0  # Run S2: load_acc_l2 added to the old reward
    fault_tracking_gain: bool = True         # R1: False takes the base task's x1.5 out of speed and yaw tracking
    fall_penalty: float = 0.0                # R1: added once at a fall
    dead_calf_contact_weight: float = 0.0    # R2, C1: per second, any contact of a leg with a failed calf

    curriculum: bool = False
    curriculum_steps_per_iteration: int = 24   # PPO num_steps_per_env, to count iterations inside the env

    # Run T1: with `oracle`, the policy also sees base linear velocity and a height scan (set by the variant)
    teacher: bool = False
    # Distillation: the observation dict also holds "teacher", run T1's 232-D input (needs height_scanner2)
    distill: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.history_length != 1:
            raise ValueError("the corridor and goal tasks use the current frame only (H = 1)")
        if self.oracle:
            self.observation_space += PAYLOAD_DIM          # effectiveness (12, added above) + load
        if self.teacher:
            if not self.oracle:
                raise ValueError("the teacher is the oracle plus velocity and height scan: set oracle too")
            pattern = self.height_scanner2.pattern_cfg
            self.observation_space += 3 + scan_num_rays(pattern.size, pattern.resolution)
        if self.distill:
            if self.oracle or self.teacher:
                raise ValueError("the distilled student sees the 45-D frame only: oracle and teacher must be off")
            pattern = self.height_scanner2.pattern_cfg
            if scan_num_rays(pattern.size, pattern.resolution) != TEACHER_EXTRA_DIM - NUM_JOINTS - PAYLOAD_DIM - 3:
                raise ValueError("the teacher's height scan must match run T1's 169 rays")
        if self.new_reward:
            self.ang_vel_reward_scale = self.new_ang_vel_xy_scale
        self.state_space = (self.observation_space + BASE_PRIVILEGED_DIM + EXTRA_CRITIC_DIM
                            + CORRIDOR_EXTRA_CRITIC_DIM)


@configclass
class CorridorBaselineEnvCfg(CorridorGo2EnvCfg):
    """Condition 1: old (base-task) reward, no curriculum."""


@configclass
class CorridorNewRewardEnvCfg(CorridorGo2EnvCfg):
    """Condition 2: new reward, no curriculum."""
    new_reward: bool = True


@configclass
class CorridorNewRewardCurrEnvCfg(CorridorGo2EnvCfg):
    """Condition 3: new reward + curriculum."""
    new_reward: bool = True
    curriculum: bool = True


@configclass
class CorridorOracleEnvCfg(CorridorGo2EnvCfg):
    """Condition 4: new reward, fixed fault sampling (as condition 2), policy also sees effectiveness and load."""
    new_reward: bool = True
    oracle: bool = True


@configclass
class CorridorOldRewardCurrEnvCfg(CorridorGo2EnvCfg):
    """Condition 5: old reward + curriculum."""
    curriculum: bool = True


ROUGH_TERRAIN_SEED = 0       # same tiles in every training and evaluation process


def rough_terrain_cfg():
    """The base task's rough-blind terrain (copied, not edited) with a fixed generator seed."""
    terrain = Go2RoughBlindEnvCfg().terrain             # a configclass instance holds its own copies
    terrain.terrain_generator.seed = ROUGH_TERRAIN_SEED
    return terrain


@configclass
class CorridorRoughOldRewardCurrEnvCfg(CorridorOldRewardCurrEnvCfg):
    """Exploratory run E1: condition 5 on the base task's rough-blind terrain.

    Healthy episodes are placed on any of the 10 difficulty levels, faulty ones on levels 0-4
    (CorridorEnv._place_on_terrain); everything else as condition 5."""

    def __post_init__(self):
        super().__post_init__()
        self.terrain = rough_terrain_cfg()


# ================================================================================================
# Goal task: condition 5 with 0-10 kg in training (L10, the L10 policy), then changes to its reward.
# ================================================================================================
@configclass
class CorridorEventL10Cfg(CorridorEventCfg):
    """As CorridorEventCfg with loads up to 10 kg (20 % of robots still empty; same offsets and height)."""
    trunk_payload = EventTerm(func=set_trunk_payload, mode="startup",
                              params={"dist": PayloadDistribution(mass_range=(0.0, 10.0))})


@configclass
class OldRewardCurrL10EnvCfg(CorridorOldRewardCurrEnvCfg):
    """L10: condition 5 settings, load 0-10 kg."""
    events: CorridorEventL10Cfg = CorridorEventL10Cfg()


@configclass
class OldRewardCurrL10SafeEnvCfg(OldRewardCurrL10EnvCfg):
    """S2: L10 plus load_acc_l2 and a higher energy weight (rewards.py)."""
    old_reward_load_acc_weight: float = STAGE2_LOAD_ACC_WEIGHT
    joints_energy_reward_scale = STAGE2_ENERGY_WEIGHT


@configclass
class OldRewardCurrL10R1EnvCfg(OldRewardCurrL10EnvCfg):
    """Run R1: L10 plus a fall penalty, without the tracking gain after a fault."""
    fault_tracking_gain: bool = False
    fall_penalty: float = R1_FALL_PENALTY


@configclass
class OldRewardCurrL10R2EnvCfg(OldRewardCurrL10R1EnvCfg):
    """Run R2: R1 plus a penalty on ground contact of a leg with a failed calf."""
    dead_calf_contact_weight: float = R2_DEAD_CALF_CONTACT_WEIGHT


@configclass
class OldRewardCurrL10C1EnvCfg(OldRewardCurrL10EnvCfg):
    """Run C1: L10 plus R2's contact penalty alone."""
    dead_calf_contact_weight: float = R2_DEAD_CALF_CONTACT_WEIGHT


@configclass
class OldRewardCurrL10C2EnvCfg(OldRewardCurrL10EnvCfg):
    """Run C2: run L10 without the tracking gain after a fault (R1 without its fall penalty)."""
    fault_tracking_gain: bool = False


@configclass
class RoughL10EnvCfg(OldRewardCurrL10EnvCfg):
    """Run Rough-L10: run L10 on the base task's rough-blind terrain (stairs, slopes,
    bumps), robots placed as in run E1."""

    def __post_init__(self):
        super().__post_init__()
        self.terrain = rough_terrain_cfg()


@configclass
class RoughL10C1EnvCfg(OldRewardCurrL10C1EnvCfg):
    """Run Rough-L10-C1, the final policy: run C1 (L10 + the dead-calf contact penalty) on the same
    rough-blind terrain."""

    def __post_init__(self):
        super().__post_init__()
        self.terrain = rough_terrain_cfg()


def teacher_scanner_cfg() -> RayCasterCfg:
    """The base task's second height scanner from its perceptive variant: 1.2 x 1.2 m, 0.1 m grid."""
    return Go2RoughVisionEnvCfg().height_scanner2


@configclass
class RoughL10TeacherEnvCfg(RoughL10EnvCfg):
    """Run T1: Rough-L10 with a privileged policy input (a reference, not a deployable policy).

    The policy sees, after the noisy 45-D frame: true effectiveness (12), load (3, scaled), base linear
    velocity (3) and a height scan around the trunk (169), all without noise. Reward, faults, load,
    terrain, curriculum and PPO settings are those of Rough-L10. Like the oracle runs, it shows what the
    policy could do with information a real robot lacks. `use_vision` makes the base task create the second scanner."""
    oracle: bool = True
    teacher: bool = True
    use_vision: bool = True
    height_scanner2: RayCasterCfg = teacher_scanner_cfg()


@configclass
class RoughL10C1DistillEnvCfg(RoughL10C1EnvCfg):
    """Distillation run: the final policy's task (Rough-L10-C1: rough ground, 0-10 kg, fault curriculum,
    dead-calf contact term) with a student that sees only the noisy 45-D frame (the fault stays hidden).
    The teacher's height scanner is created only to build T1's input; the student never reads it. The
    reward is computed and logged but not used by distillation."""
    distill: bool = True
    use_vision: bool = True
    height_scanner2: RayCasterCfg = teacher_scanner_cfg()


CORRIDOR_VARIANTS = {
    "Baseline": CorridorBaselineEnvCfg,
    "NewReward": CorridorNewRewardEnvCfg,
    "NewReward-Curr": CorridorNewRewardCurrEnvCfg,
    "Oracle": CorridorOracleEnvCfg,
    "OldReward-Curr": CorridorOldRewardCurrEnvCfg,
    "Rough-OldReward-Curr": CorridorRoughOldRewardCurrEnvCfg,       # exploratory run E1
    "OldReward-Curr-L10": OldRewardCurrL10EnvCfg,                   # Run L10
    "OldReward-Curr-L10-Safe": OldRewardCurrL10SafeEnvCfg,          # Run S2
    "OldReward-Curr-L10-R1": OldRewardCurrL10R1EnvCfg,              # Run R1
    "OldReward-Curr-L10-R2": OldRewardCurrL10R2EnvCfg,              # Run R2
    "OldReward-Curr-L10-C1": OldRewardCurrL10C1EnvCfg,              # Run C1
    "OldReward-Curr-L10-C2": OldRewardCurrL10C2EnvCfg,              # Run C2
    "Rough-L10": RoughL10EnvCfg,                                    # Run Rough-L10
    "Rough-L10-C1": RoughL10C1EnvCfg,                               # Run Rough-L10-C1 (final policy)
    "Rough-L10-Teacher": RoughL10TeacherEnvCfg,                     # Run T1 (privileged reference)
}
# Distillation (student of T1); registered with its own runner settings in tasks.py
DISTILL_VARIANTS = {
    "Rough-Distill": RoughL10C1DistillEnvCfg,
}

"""Register the gym tasks
    ME5418-Go2-Flat-<variant>      Flat walking: P1-Nominal, P2-H1, P3-H2, P3-H4, P3-H8, P4-Oracle
    ME5418-Go2-Corridor-<variant>  Corridor task: Baseline, NewReward, NewReward-Curr, Oracle, OldReward-Curr,
                                   the exploratory Rough-OldReward-Curr (run E1),
                                   and the goal task's OldReward-Curr-L10, OldReward-Curr-L10-Safe,
                                   OldReward-Curr-L10-R1, OldReward-Curr-L10-R2, OldReward-Curr-L10-C1,
                                   OldReward-Curr-L10-C2, the rough-ground Rough-L10 and Rough-L10-C1 (final policy),
                                   and the privileged reference Rough-L10-Teacher (run T1);
                                   Rough-Distill: a 45-D recurrent student distilled from T1

Within each part the variants share the environment class, randomization and PPO settings; they
differ only in the fields set in env_cfg.py.
"""
import gymnasium as gym
from .base.rsl_rl_ppo_cfg import FlatPPORunnerCfg
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg, RslRlDistillationRunnerCfg, RslRlDistillationStudentTeacherRecurrentCfg,
)

from .env import CorridorEnv, HiddenFaultEnv
from .env_cfg import CORRIDOR_VARIANTS, DISTILL_VARIANTS, VARIANTS


@configclass
class HiddenFaultPPORunnerCfg(FlatPPORunnerCfg):
    """The learning agent's settings: the base task's flat-terrain PPO (4096 envs x 24 steps, 3 x 128 ELU MLPs,
    5 epochs x 4 mini-batches, clip 0.2, gamma 0.99, lambda 0.95, entropy 0.005, adaptive LR with KL target 0.01)."""
    experiment_name = "me5418_hidden_fault"
    save_interval = 100


TASK_IDS = {}
for variant, cfg_cls in VARIANTS.items():
    task_id = f"ME5418-Go2-Flat-{variant}"
    gym.register(
        id=task_id,
        entry_point=HiddenFaultEnv,
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": cfg_cls,
                "rsl_rl_cfg_entry_point": f"{__name__}:HiddenFaultPPORunnerCfg"},
    )
    TASK_IDS[variant] = task_id


@configclass
class CorridorPPORunnerCfg(HiddenFaultPPORunnerCfg):
    """Same PPO settings as flat walking."""
    experiment_name = "me5418_corridor"


for variant, cfg_cls in CORRIDOR_VARIANTS.items():
    task_id = f"ME5418-Go2-Corridor-{variant}"
    gym.register(
        id=task_id,
        entry_point=CorridorEnv,
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": cfg_cls,
                "rsl_rl_cfg_entry_point": f"{__name__}:CorridorPPORunnerCfg"},
    )
    TASK_IDS[variant] = task_id


# Run T1, the teacher: its actor weights are loaded as the frozen teacher (StudentTeacherRecurrent.load_state_dict
# maps "actor.*" to "teacher.*"; T1 has no observation normalizer). Path relative to logs/rsl_rl/me5418_corridor;
# in this package pass the supplied teacher instead: train.py ... --checkpoint models/Teacher-T1/model_9999.pt
TEACHER_RUN = "2026-11-13_02-55-19_Rough-L10-Teacher_s0"
TEACHER_CHECKPOINT = "model_9999.pt"


@configclass
class DistillRunnerCfg(RslRlDistillationRunnerCfg):
    """Teacher-student distillation (DAgger style): the student acts in the environment, and after each rollout of
    24 steps per robot it is regressed (MSE) onto the teacher's actions in the same states. Student: the noisy
    45-D frame, normalized, into a 1-layer GRU (256) and a 3 x 128 ELU MLP; the GRU state is carried across
    rollouts and reset per robot at episode end. Teacher: T1's 3 x 128 ELU MLP on its 232-D input."""
    num_steps_per_env = 24            # as PPO, so the fault curriculum counts iterations the same way
    max_iterations = 3000
    save_interval = 100
    experiment_name = "me5418_corridor"
    obs_groups = {"policy": ["policy"], "teacher": ["teacher"]}
    load_run = TEACHER_RUN
    load_checkpoint = TEACHER_CHECKPOINT
    policy = RslRlDistillationStudentTeacherRecurrentCfg(
        init_noise_std=0.1,           # small execution noise on the student's actions while collecting
        noise_std_type="scalar",
        student_obs_normalization=True,
        teacher_obs_normalization=False,
        student_hidden_dims=[128, 128, 128],
        teacher_hidden_dims=[128, 128, 128],
        activation="elu",
        rnn_type="gru",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
        teacher_recurrent=False,
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=5,
        learning_rate=1.0e-3,
        gradient_length=12,           # truncated backpropagation through time: 12 steps (0.24 s) per update
        max_grad_norm=1.0,
        loss_type="mse",
    )


for variant, cfg_cls in DISTILL_VARIANTS.items():
    task_id = f"ME5418-Go2-Corridor-{variant}"
    gym.register(
        id=task_id,
        entry_point=CorridorEnv,
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": cfg_cls,
                "rsl_rl_cfg_entry_point": f"{__name__}:DistillRunnerCfg"},
    )
    TASK_IDS[variant] = task_id

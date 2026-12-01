# Fault-Tolerant Quadruped Locomotion under Hidden Actuator Failures (PPO, Isaac Lab)

A **blind PPO policy for the Unitree Go2** that keeps walking to a goal 10 m away with an unknown 0–10 kg load after one
of its 12 motors weakens or dies mid-walk — **without being told that anything failed**.
Includes a privileged teacher → GRU student distillation (DAgger) and a model-based trot/Raibert baseline evaluated on
identical episodes.

<p align="center">
  <img src="docs/media/learned_vs_conventional.gif" width="49%" alt="Learned policy vs conventional trot after a calf motor dies">
  <img src="docs/media/stairs_dead_motor.gif" width="49%" alt="Learned policy walking down stairs with a dead calf motor and 5 kg load">
</p>
<p align="center"><sub>Left: same episode, learned policy (left) vs conventional trot (right) after the front-left calf motor dies at t = 4 s.
Right: rear-right calf motor dead, 5 kg load, stairs on a terrain tile not used in training (3× speed).</sub></p>

**Highlights**

- **85 %** of dead-motor episodes reach the goal on flat ground vs **9 %** for a hand-tuned trot/Raibert controller (864 identical episodes, all 12 motors).
- A **dead-calf contact penalty** derived from a simple statics argument stops the policy from dragging a failed leg: rough-terrain falls with a dead motor 0.40 → 0.26.
- **Teacher → student distillation** into a GRU policy on the same 45 onboard readings raises rough-terrain arrival from 0.36 to 0.57.
- Observation-history ablation (6 conditions × 3 seeds): fault-randomized training doubles post-fault velocity tracking (0.72 vs 0.36); frame history gives no measurable gain.

📄 [Project report (PDF)](docs/report.pdf) · 🎬 [Full video (3.5 min)](docs/media/project_video.mp4) · built on
[iit-DLSLab/fault-locomotion-isaaclab](https://github.com/iit-DLSLab/fault-locomotion-isaaclab) and
[rsl_rl](https://github.com/leggedrobotics/rsl_rl) (see [`source/THIRD_PARTY.md`](source/THIRD_PARTY.md)).

> NUS ME5418 (Machine Learning in Robotics) group project, Group 1 (team of 3), Oct–Nov 2026.

---

## Course submission README


A Unitree Go2 walks to a goal 10 m away with an unknown 0-10 kg load. Partway, one of its 12 motors fails (its torque
is multiplied by alpha; alpha = 0 is a dead motor), and the policy is **not told** which motor failed or that anything
failed. It has to notice the failure from its own joint and body readings, keep walking and reach the goal. Training
uses PPO in Isaac Lab on flat ground and on stairs, slopes and bumps.

This folder holds the training code, the trained models, a conventional controller as a baseline, a CPU validation,
a GPU demo, unit tests and the evaluation results. The video and the reports are separate files in the submission.

| Model | What it is |
|---|---|
| `models/Rough-L10-C1/` | **Final policy.** PPO; actor 45 -> 3 x 128 ELU -> 12 on the 45 onboard readings |
| `models/Student-D1/` | Second deployable policy: same 45 readings, plus a GRU memory; distilled from Teacher-T1 |
| `models/Teacher-T1/` | Privileged teacher (also told the fault, load, velocity and ground); not deployable, needed to train the student |

## Quick start

**CPU validation** (any computer, a few seconds):

```bash
conda env create -f environment.yml
conda activate me5418final
python validate.py                                   # or: --policy Rough-L10-C1 / Student-D1
for t in tests/test_*.py; do PYTHONPATH=source python $t; done      # unit tests
```

`validate.py` rebuilds both policy networks in plain PyTorch and replays one goal episode of each, recorded in Isaac
Lab (`data/*.npz`: front-left calf motor dead from 4 s, 5 kg load). It checks that the rebuilt network gives the
actions the policy produced in the simulator (largest difference about 6e-6), prints the episode (distance to the
goal, trunk height) and shows how the policy moves the failed leg after the fault.

**GPU demo** (Linux, NVIDIA GPU, about 13 minutes): `./demo_gpu.sh`, after the setup below. It runs a short PPO and
a short distillation training check, evaluates Rough-L10-C1, Student-D1 and the conventional baseline on a small goal
test set, and records one video of each.

## Method in brief

| | |
|---|---|
| Observation (45) | base angular velocity, gravity in the body frame, velocity command, joint positions and velocities, last action; no fault, load or base velocity |
| Action (12) | joint position offsets, turned into torques by a PD controller and the motor model; policy at 50 Hz |
| Agent | PPO (rsl_rl), 4096 robots x 24 steps per iteration, asymmetric critic (103 inputs incl. the true fault and load) |
| Reward | the base task's locomotion reward plus our **dead-calf contact penalty** (-2 per second while a leg whose calf motor has failed touches the ground); the reward reads the true fault, the policy never does |
| Training conditions | one motor fails at a random time in 85 % of episodes, alpha from our mild-to-severe curriculum; 0-10 kg load; rough terrain the robot cannot see; 10000 iterations, about 7 h on an RTX 5070 |
| Student | GRU (256) memory on the same 45 readings, trained by distillation (rsl_rl `Distillation`, DAgger style) to copy the teacher's actions; 3000 iterations, about 2 h |
| Tests | a goal 10 m away appears at the fault onset; a fixed outer controller steers; the same episodes for every method |
| Conventional baseline | `source/me5418_fault/conventional.py`: fixed trot, Raibert foot placement, leg inverse kinematics, virtual-model forces; hand-tuned on healthy robots, flat ground |

## Results (dead motor, arrived / fell while walking)

| Test set (episodes) | Rough-L10-C1 | Student-D1 | Teacher-T1 (not deployable) | Conventional |
|---|---|---|---|---|
| Flat ground, 0-8 kg (864) | 0.85 / 0.10 | 0.86 / 0.08 | 0.94 / 0.03 | 0.09 / 0.59 |
| Rough ground, tiles not used in training (2160) | 0.36 / 0.26 | 0.57 / 0.28 | 0.67 / 0.20 | 0.01 / 0.61 |
| Flat ground, 10 and 12 kg (576) | 0.80 / 0.15 | 0.77 / 0.15 | 0.88 / 0.07 | 0.03 / 0.55 |

Healthy robots on flat ground reach the goal in 100 % (Rough-L10-C1) and 88 % (conventional) of episodes. The
student walks better on rough ground, but falls about three times as often in the scripted lie-down after arriving
(not trained by any policy), so Rough-L10-C1 stays the final policy. One training run per policy; the choice was
made after all results were known. Details by motor, load and fault severity: `validation/walking_comparison.md`,
`validation/evaluation/`, `validation/student/`, `validation/conventional/`; discussion in the reports.

## Setup, training and evaluation in Isaac Lab (Linux, NVIDIA GPU)

```bash
./setup_training.sh                 # conda environment me5418train: Python 3.11.13, torch 2.7.0+cu128, Isaac Sim 5.1.0,
                                    # Isaac Lab v2.3.2 (about 25 GB, no sudo); the rest of the code is in source/
conda activate me5418train
./demo_gpu.sh                       # the GPU demo; output in work/demo_gpu/
```

Single commands and the full training runs:

```bash
export OMNI_KIT_ACCEPT_EULA=YES     # after reading NVIDIA's licence for Isaac Sim
export PYTHONPATH=$PWD/source
mkdir -p work && cd work            # logs and checkpoints go here

# short check, under a minute after the first start of Isaac Sim (which takes a few minutes)
python ../scripts/train.py --task ME5418-Go2-Corridor-Rough-L10-C1 --num_envs 64 --max_iterations 3 --headless --logger tensorboard --seed 0 --run_name check

# the full run behind models/Rough-L10-C1: about 7 h, about 6 GB of GPU memory
python ../scripts/train.py --task ME5418-Go2-Corridor-Rough-L10-C1 --num_envs 4096 --max_iterations 10000 --headless --logger tensorboard --seed 0 --run_name Rough-L10-C1_s0

# evaluate the supplied policy on the goal test sets (each a few minutes); writes summary.txt and episodes.csv
python ../scripts/evaluate.py --task ME5418-Go2-Corridor-Rough-L10-C1 --checkpoint ../models/Rough-L10-C1/model_9999.pt --protocol goal --policy-name Rough-L10-C1 --out eval_flat --headless
python ../scripts/evaluate.py --task ME5418-Go2-Corridor-Rough-L10-C1 --checkpoint ../models/Rough-L10-C1/model_9999.pt --protocol goal --rough-goal --terrain-seed 1 --policy-name Rough-L10-C1 --out eval_rough --headless

# the student: distil the supplied teacher (about 2 h), evaluate on its task (same task, plus the teacher's input)
python ../scripts/train.py --task ME5418-Go2-Corridor-Rough-Distill --checkpoint ../models/Teacher-T1/model_9999.pt --num_envs 4096 --max_iterations 3000 --headless --logger tensorboard --seed 0 --run_name Rough-Distill_s0
python ../scripts/evaluate.py --task ME5418-Go2-Corridor-Rough-Distill --checkpoint ../models/Student-D1/model_2999.pt --protocol goal --rough-goal --terrain-seed 1 --policy-name Student-D1 --out eval_student_rough --headless

# the teacher itself (about 6 h): task ME5418-Go2-Corridor-Rough-L10-Teacher, same command as the final policy

# the conventional baseline on the same test sets: --controller trot instead of --checkpoint
python ../scripts/evaluate.py --task ME5418-Go2-Corridor-Rough-L10-C1 --controller trot --protocol goal --policy-name Conventional --out eval_conv_flat --headless

# one video (add --save-trace episode.npz to record a file for validate.py); with --controller trot the baseline
python ../scripts/record_onset.py --task ME5418-Go2-Corridor-Rough-L10-C1 --checkpoint ../models/Rough-L10-C1/model_9999.pt --fault FL_calf_joint --alpha 0 --onset 4 --payload 5 0 0 --goal-bearing 0 --out videos --headless
```

`--logger tensorboard` is needed (the default logger, wandb, is not installed). The other trained configurations
(flat walking with and without history, the oracle, the corridor-task reward and curriculum runs, the goal-task
reward runs) are listed in `source/me5418_fault/env_cfg.py` (`VARIANTS`,
`CORRIDOR_VARIANTS`, `DISTILL_VARIANTS`) and registered as `ME5418-Go2-Flat-<name>` and `ME5418-Go2-Corridor-<name>`. The models were
trained on Ubuntu 24.04, RTX 5070, driver 580.

## Folder structure

```
ME5418_Group1_code/
|-- README.md                       this file
|-- validate.py                     CPU VALIDATION: both supplied networks replay a recorded episode each
|-- data/episode_FL_calf_5kg*.npz   those episodes (Rough-L10-C1; _student: Student-D1): 45 inputs and 12 actions per
|                                   control step, goal distance, height
|-- environment.yml                 CPU environment for validate.py and the tests
|-- demo_gpu.sh                     GPU DEMO: training checks, both policies vs the conventional baseline, videos (Isaac Lab)
|-- setup_training.sh               installs the GPU training environment from scratch
|-- environment_training.yml        conda environment for training (used by setup_training.sh)
|-- requirements_training_lock.txt  exact package versions of the training runs
|-- models/Rough-L10-C1/            the final policy: model_9999.pt (rsl_rl checkpoint), agent.yaml and env.yaml
|                                   (the run's settings)
|-- models/Student-D1/              the distilled student: model_2999.pt (student and frozen teacher weights), settings
|-- models/Teacher-T1/              the privileged teacher: model_9999.pt (needed to train the student), settings
|-- source/THIRD_PARTY.md           what in source/ comes from where, with versions and licences
|-- source/me5418_fault/            OUR TASK PACKAGE
|   |-- base/                       base Go2 task: environment base class, reward terms, robot and motor model
|   |-- fault_model.py              fault schedule (which motor, how strong, when) and the fault curriculum
|   |-- actuators.py                motor torque x alpha after the base task's motor model
|   |-- env.py                      hidden-fault environment: applies the fault, builds observations, reward changes,
|   |                               goal task, scripted lie-down
|   |-- env_cfg.py, tasks.py        one configuration per training run; task registration, PPO and distillation settings
|   |-- payload.py, route.py        the load; corridor and goal controllers, abort rule, lie-down script
|   |-- rewards.py, terrain.py      our reward terms; rough-ground helpers
|   |-- conventional.py             the conventional baseline: trot, Raibert foot placement, leg IK, virtual-model forces
|   `-- metrics.py                  test episodes, gait measures, goal-task measures and summaries
|-- source/rsl_rl/                  PPO and distillation library, unchanged
|-- scripts/                        train.py, evaluate.py (test sets), record_onset.py (videos, episode files),
|                                   export_training_curves.py need Isaac Lab and a GPU; walking_compare.py runs anywhere
|-- tests/                          test_*.py: CPU unit tests of our code; isaac_*_check.py: checks that need Isaac Lab
`-- validation/                     training curves, walking_comparison.md, evaluation summaries (evaluation/:
                                    Rough-L10-C1, student/: Student-D1, conventional/: the baseline),
                                    episodes/: per-episode results of all five
```

## Where to find what in the code

The environment classes build on each other: `FaultLocomotionEnv` (`base/fault_locomotion_env.py`) ->
`HiddenFaultEnv` -> `CorridorEnv` (both in `env.py`). Paths are under `source/me5418_fault/` unless they start with `source/rsl_rl/`.

| To read | Go to |
|---|---|
| One PPO iteration; rollout, GAE, clipped objective | `source/rsl_rl/runners/on_policy_runner.py` (`learn`), `source/rsl_rl/algorithms/ppo.py` |
| Actor and critic networks | `source/rsl_rl/modules/actor_critic.py`; sizes and PPO settings in `base/rsl_rl_ppo_cfg.py`, `tasks.py` |
| Policy input (45) and critic input (103) | `env.py` (`HiddenFaultEnv._get_observations`, `_extra_critic_inputs`) |
| The fault and how it is hidden | `fault_model.py` (`FaultSchedule`), `actuators.py`, `env.py` (`_apply_fault`) |
| Fault curriculum | `fault_model.py` (`FaultCurriculum`), `env.py` (`CorridorEnv._reset_idx`) |
| Load | `payload.py` |
| Reward formulas and weights | `base/custom_rewards.py`, `base/go2_env_cfg.py`; our terms in `rewards.py` (`dead_calf_contact`), applied in `env.py` |
| Rough ground | `terrain.py`, `env_cfg.py` (`rough_terrain_cfg`, `RoughL10C1EnvCfg`) |
| Goal, outer controller, lie-down | `route.py`, `env.py` (`set_goal_evaluation`, `_apply_lie_down_targets`) |
| What ends an episode | `base/fault_locomotion_env.py` (`_get_dones`), `env.py` (`CorridorEnv._get_dones`) |
| Test episodes and goal-task measures | `metrics.py` (`GoalRecorder`, `goal_summary_text`), `scripts/evaluate.py` |
| Conventional baseline | `conventional.py` (`TrotController`); tuned with `tests/isaac_conventional_check.py` |
| Teacher's input (232) | `env.py` (`_teacher_extras`, the "teacher" group in `CorridorEnv._get_observations`), `terrain.py` (`teacher_observation`) |
| Distillation: student network, loss, DAgger loop | `tasks.py` (`DistillRunnerCfg`), `source/rsl_rl/modules/student_teacher_recurrent.py`, `source/rsl_rl/algorithms/distillation.py`, `source/rsl_rl/runners/distillation_runner.py` |

## Existing code and libraries

All code the agent runs is in this folder, so it can be read without downloading anything (`source/THIRD_PARTY.md`):

- `source/me5418_fault/base/`, `scripts/train.py`, `scripts/cli_args.py`: the base task, the Go2 fault-locomotion
  task [iit-DLSLab/fault-locomotion-isaaclab](https://github.com/iit-DLSLab/fault-locomotion-isaaclab) v2.3.2
  (BSD-3): robot and motor model, locomotion reward terms and weights, environment base class, randomization, PPO
  settings. Formulas and values unchanged. Its own policies are told which leg failed; ours are not.
- `source/rsl_rl/`: `rsl-rl-lib` 3.3.0 (BSD-3), unchanged.
- Everything else was written for this project: the fault model and hidden-fault observation, fault curriculum,
  load, goal task with outer controller and lie-down, reward terms and reward runs, the privileged teacher's input
  and the distillation setup (task, teacher input, settings; the algorithm is rsl_rl's), evaluation protocols and
  measures, the conventional baseline, the validation, the tests.

Software: Isaac Sim 5.1.0 and Isaac Lab v2.3.2 (NVIDIA, installed by `setup_training.sh`), PyTorch 2.7.0, NumPy 1.26.0,
Python 3.11.13. Exact training versions: `requirements_training_lock.txt`.

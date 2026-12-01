# Code in this folder

| Folder | What it is | Source |
|---|---|---|
| `me5418_fault/` | Our task package: fault model, observations, curriculum, load, controllers, reward changes, metrics | Written for this project |
| `me5418_fault/base/` | Base Go2 task: environment base class, reward terms and weights, randomization, robot and motor model, PPO settings | [iit-DLSLab/fault-locomotion-isaaclab](https://github.com/iit-DLSLab/fault-locomotion-isaaclab) v2.3.2, commit a85654c, BSD-3-Clause (`LICENSE` inside); `pace_actuator*.py` Apache-2.0 (ETH Zurich, `LICENSE_APACHE-2.0`). Formulas and values unchanged; other robots and the tuner removed, folders flattened, imports adjusted, explanatory comments added |
| `../scripts/train.py`, `../scripts/cli_args.py` | Training entry point | Same published task, BSD-3-Clause; `train.py` adds one import that registers our tasks |
| `rsl_rl/` | PPO, rollout storage, actor-critic, training runner | `rsl-rl-lib` 3.3.0 from PyPI, unchanged, BSD-3-Clause (`LICENSE` inside) |

All the code behind the agent can be read in this zip. With `source/` on `PYTHONPATH`, training runs these copies.

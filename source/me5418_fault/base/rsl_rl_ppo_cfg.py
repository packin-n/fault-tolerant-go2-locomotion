# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""PPO and network settings of the base task. Our tasks use FlatPPORunnerCfg unchanged except for the log name and save interval (../tasks.py).

Each iteration: 24 steps per robot, then 5 epochs x 4 mini-batches. The moe_cfg and morphologycal_symmetries_cfg fields belong to extensions our runs do not use."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from pathlib import Path
from dataclasses import MISSING

from copy import deepcopy
from . import moe_cfg
from . import morphosymm_cfg


@configclass
class FlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Settings of every run: separate 3 x 128 ELU actor and critic, clip 0.2, gamma 0.99, lambda 0.95, entropy 0.005, adaptive learning rate with KL target 0.01."""
    num_steps_per_env = 24
    max_iterations = 2500
    save_interval = 50
    experiment_name = "flat_direct"
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCritic", #ActorCritic, ActorCriticRecurrent, ActorCriticMoE
        init_noise_std=1.0,
        actor_hidden_dims=[128, 128, 128],
        critic_hidden_dims=[128, 128, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO", #PPO
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive", #fixed, adaptive
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

    # Mixture of Expert Stuff
    moe_cfg = moe_cfg.moe_cfg   

    # Morphosymm-rl Related Stuff
    morphologycal_symmetries_cfg = morphosymm_cfg.morphologycal_symmetries_cfg
 


@configclass
class RoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Settings of the published rough-ground task. Not used by our tasks."""
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 50
    experiment_name = "rough_direct"
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCritic", #ActorCritic, ActorCriticRecurrent, ActorCriticMoE
        init_noise_std=1.0,
        actor_hidden_dims=[128, 128, 128],
        critic_hidden_dims=[128, 128, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO", #PPO
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

    # Mixture of Expert Stuff
    moe_cfg = moe_cfg.moe_cfg    

    # Morphosymm-rl Related Stuff
    morphologycal_symmetries_cfg = morphosymm_cfg.morphologycal_symmetries_cfg


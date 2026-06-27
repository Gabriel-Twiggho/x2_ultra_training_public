# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO configuration for the manager-based A2 velocity task."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class A2VelocityFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO settings for the flat manager-based A2 walking experiment."""

    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 500
    experiment_name = "a2_velocity_manager_flat"
    run_name = "A2_Velocity_Flat_Manager"
    logger = "tensorboard"
    clip_actions = 1.0

    obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class A2VelocityG1LikePPORunnerCfg(A2VelocityFlatPPORunnerCfg):
    """PPO settings for the G1-like manager-based A2 experiment."""

    max_iterations = 1500
    save_interval = 100
    experiment_name = "a2_velocity_manager_g1_like"
    run_name = "A2_Velocity_G1Like_Manager"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class A2ReferenceImitationPPORunnerCfg(A2VelocityFlatPPORunnerCfg):
    """PPO settings for the real-walk reference-imitation experiment."""

    max_iterations = 2000
    save_interval = 200
    experiment_name = "a2_reference_imitation"
    run_name = "A2_Reference_Imitation"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class A2ReferenceImitation2PPORunnerCfg(A2ReferenceImitationPPORunnerCfg):
    """PPO settings for stage-2 locomotion fine-tuning after imitation."""

    max_iterations = 5000
    save_interval = 200
    experiment_name = "a2_reference_imitation"
    run_name = "A2_Reference_Imitation_2_Finetune"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.006,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class A2ReferenceStraightPolishPPORunnerCfg(A2ReferenceImitationPPORunnerCfg):
    """PPO settings for straight-gait polish after reference imitation."""

    max_iterations = 1500
    save_interval = 100
    experiment_name = "a2_reference_imitation"
    run_name = "A2_Reference_Straight_Polish"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.006,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

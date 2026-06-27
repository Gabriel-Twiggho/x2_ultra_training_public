# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO configuration for the A2/X2 walking task."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class A2WalkingPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner config for the direct A2 walking environment.

    ``RslRlPpoActorCriticCfg`` is deprecated for newer RSL-RL versions. The
    current style defines the actor and critic models separately with
    ``RslRlMLPModelCfg``.
    """

    num_steps_per_env = 24
    max_iterations = 43000
    save_interval = 1000
    experiment_name = "a2_walking"
    run_name = "Walking_Training"
    logger = "tensorboard"

    obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=False,
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0, #weight on critic/value prediction loss
        use_clipped_value_loss=True, #limit critic value updates for stability
        clip_param=0.2, # PPO policy ratio clipping range, mainly limits actor policy change
        entropy_coef=0.05, #encourages exploration by rewarding policy entropy
        num_learning_epochs=5, #passes over collected rollout batch
        num_mini_batches=4, #how many mini-batches to train the policy (should be less than num_learning_epochs and num_steps_per_env)
        learning_rate=1.0e-3, #change in the step size of the policy
        schedule="adaptive", #how to schedule the learning rate (adaptive, fixed)
        gamma=0.99, #the discount factor (how much to discount the future rewards)
        lam=0.95, #the lambda parameter (how much to weight the future rewards)
        desired_kl=0.01, #how different the new policy should be from the old policy
        max_grad_norm=1.0, #the maximum gradient norm (how much to clip the gradient)
    )


@configclass
class A2WalkingBerkeleyPPORunnerCfg(A2WalkingPPORunnerCfg):
    """Separate runner name for the Berkeley-style direct reward variant."""

    experiment_name = "a2_walking_berkeley_direct"
    run_name = "Berkeley_Direct_Training"


@configclass
class A2WalkingBerkeleyV1PPORunnerCfg(A2WalkingBerkeleyPPORunnerCfg):
    """Separate runner name for the stricter Berkeley-style reward variant."""

    experiment_name = "a2_walking_berkeley_direct_v1"
    run_name = "Berkeley_Direct_V1_Training"

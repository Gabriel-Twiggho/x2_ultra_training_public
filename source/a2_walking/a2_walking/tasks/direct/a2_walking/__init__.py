# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="A2-Walking-Direct-v0",
    entry_point=f"{__name__}.a2_walking_env:A2WalkingEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.a2_walking_env_cfg:A2WalkingEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2WalkingPPORunnerCfg",
    },
)

gym.register(
    id="A2-Walking-Berkeley-Direct-v0",
    entry_point=f"{__name__}.a2_walking_berkeley_env:A2WalkingBerkeleyEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.a2_walking_berkeley_env_cfg:A2WalkingBerkeleyEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2WalkingBerkeleyPPORunnerCfg",
    },
)

gym.register(
    id="A2-Walking-Berkeley-Direct-v1",
    entry_point=f"{__name__}.a2_walking_berkeley_env:A2WalkingBerkeleyEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.a2_walking_berkeley_env_cfg:A2WalkingBerkeleyV1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2WalkingBerkeleyV1PPORunnerCfg",
    },
)

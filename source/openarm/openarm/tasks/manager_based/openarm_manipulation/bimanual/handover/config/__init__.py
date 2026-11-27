# Copyright 2025 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import gymnasium as gym

from . import agents

for robot, config_robot in [("Bi", ""), ("Cell", "Cell")]:
    for suffix, config_suffix in [("", ""), ("-Play", "_PLAY")]:
        gym.register(
            id=f"Isaac-Handover-Cube-OpenArm-V2-{robot}{suffix}-v0",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": (
                    f"{__name__.rsplit('.', 1)[0]}.handover_env_cfg:OpenArmV2{config_robot}HandoverEnvCfg{config_suffix}"
                ),
                "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:OpenArmV2{config_robot}HandoverPPORunnerCfg",
            },
        )

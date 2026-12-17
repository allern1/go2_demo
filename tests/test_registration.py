# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import go2_demo.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "Go2Demo-Locomotion-GO2": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "go2_demo.tasks.locomotion.config.go2.go2_env_cfg:Go2DemoEnvCfg",
        },
        "Aer-Locomotion-GO2": {
            "entry_point": "go2_demo.tasks.locomotion.config.go2.aer_env:AERManagerBasedRLEnv",
            "env_cfg_entry_point": "go2_demo.tasks.locomotion.config.go2.adaptive_env_cfg:Go2AdaptiveEnvCfg",
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]

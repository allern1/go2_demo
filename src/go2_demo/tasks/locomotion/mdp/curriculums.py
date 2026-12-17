# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum terms for the adaptive velocity-tracking task."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int] | slice,
    reward_term_name: str = "track_lin_vel_xy",
) -> torch.Tensor:
    """课程学习：根据线速度跟踪奖励逐步扩大速度指令范围。

    当速度跟踪奖励超过目标权重的 80% 时，将 ``lin_vel_x`` / ``lin_vel_y``
    的采样范围向 ``limit_ranges`` 扩张；每次步长 0.1 m/s。
    """
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges
    reward_term = env.reward_manager.get_term_cfg(reward_term_name)

    if env.common_step_counter % env.max_episode_length == 0:
        reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            for attr in ("lin_vel_x", "lin_vel_y"):
                current = torch.tensor(getattr(ranges, attr), device=env.device)
                lower, upper = getattr(limit_ranges, attr)
                setattr(ranges, attr, torch.clamp(current + delta_command, lower, upper).tolist())

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)


def terrain_levels_vel(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int] | slice,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """课程学习：根据机器人的行走距离调整地形等级。

    对于平面地形（没有 ``terrain_generator``），直接返回 0，避免访问空对象。
    """
    terrain = env.scene.terrain
    if getattr(terrain, "terrain_generator", None) is None:
        return torch.zeros((), device=env.device)

    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("base_velocity")
    distance = torch.linalg.norm(asset.data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
    move_down = distance < torch.linalg.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
    move_down *= ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum terms for the velocity-tracking locomotion environments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.terrains import TerrainImporter


def terrain_levels_vel(
    env: ManagerBasedRLEnv, env_ids: Sequence[int], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Curriculum based on the distance the robot walked when commanded to move at a desired velocity.

    This term is used to increase the difficulty of the terrain when the robot walks far enough and decrease the
    difficulty when the robot walks less than half of the distance required by the commanded velocity.

    .. note::
        It is only possible to use this term with the terrain type ``generator``. For further information
        on different terrain types, check the :class:`isaaclab.terrains.TerrainImporter` class.

    Returns:
        The mean terrain level for the given environment ids.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_command("base_velocity")
    # compute the distance the robot walked, 机器人在它自己这个地形块内，从地形原点出发，在水平面（XY）走了多远。
    distance = torch.linalg.norm(asset.data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)  # root_pos_w：机器人 base 在世界坐标系下的位置
    # robots that walked far enough progress to harder terrains
    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2  # 机器人距离当前地形块原点的平面距离，大于这块地形 X 方向长度的一半 → move_up = True，触发升级到更高难度地形。注意前面的 distance 是 XY 平面欧氏距离：
    # robots that walked less than half of their required distance go to simpler terrains, command[env_ids, :2]：base_velocity 命令里的目标水平速度 \((v_x, v_y)\)
    move_down = distance < torch.linalg.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5      # env.max_episode_length_s：一个 episode 最长多少秒,机器人现在离地形原点的距离，还不到 “预期半程距离” → 标记为倾向降级
    move_down *= ~move_up       # 只有不满足 move_up 的那些环境，才保留 move_down；已经满足 move_up 的，强制取消降级, 设计意图是规则优先级：升级优先于降级。
    # update terrain levels
    terrain.update_env_origins(env_ids, move_up, move_down)  # 所有不同难度的地形块都是提前一次性预先生成好的
    # return the mean terrain level
    return torch.mean(terrain.terrain_levels.float()) # terrain.terrain_levels 是一个张量，每个元素对应一个环境当前的地形等级（决定它下次 reset 会去哪一档地形）。torch.mean(terrain.terrain_levels.float()) 就是：全部环境的地形等级取平均值。
